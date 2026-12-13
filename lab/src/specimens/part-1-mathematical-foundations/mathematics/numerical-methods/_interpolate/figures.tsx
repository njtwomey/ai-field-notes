import { gcvScore, gram, posteriorCovariance, solvePenalised } from 'omai-engine/gam'
import { akima, cubicSpline, interp1d, lagrange, pchip, type PPoly } from 'omai-engine/numerics/interpolate'
import { polyder, polyval } from 'omai-engine/numerics/polynomial'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { ps } from 'omai-engine/stats/smoothing'
import { linspace, matmul, reshape, mul, sum, tensor, toArray, toFlat, type Tensor } from 'omai-engine/tensor'
import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'

const SEED = 1
const GRID_X = toFlat(linspace(0, 10, 401))

const START: [number, number][] = [
  [0.5, 1],
  [2, 1.2],
  [3, 3.5],
  [4.5, 3.6],
  [6, 1],
  [7.5, 1.3],
  [9.5, 4],
]

type MethodName = 'linear' | 'natural cubic' | 'not-a-knot cubic' | 'PCHIP' | 'Akima' | 'polynomial'
const METHODS: MethodName[] = ['linear', 'natural cubic', 'not-a-knot cubic', 'PCHIP', 'Akima', 'polynomial']

/** The interpolant's values and second derivative on the grid, from omai-engine's interpolators. */
function interpolate(method: MethodName, x: number[], y: number[]): { f: number[]; d2: number[] } {
  if (method === 'linear') {
    // Piecewise linear: f″ is zero inside every piece (and undefined at the knots).
    return { f: toFlat(interp1d(x, y, { fillValue: 'extrapolate' })(GRID_X) as Tensor), d2: GRID_X.map(() => 0) }
  }
  if (method === 'polynomial') {
    // The degree-6 interpolating polynomial in power form, lowest coefficient first.
    const c = lagrange(x, y)
    return { f: toFlat(polyval(GRID_X, c) as Tensor), d2: toFlat(polyval(GRID_X, polyder(c, 2)) as Tensor) }
  }
  const pp: PPoly =
    method === 'natural cubic'
      ? cubicSpline(x, y, 'natural')
      : method === 'not-a-knot cubic'
        ? cubicSpline(x, y)
        : method === 'PCHIP'
          ? pchip(x, y)
          : akima(x, y)
  return { f: toFlat(pp.evaluate(GRID_X) as Tensor), d2: toFlat(pp.evaluate(GRID_X, 2) as Tensor) }
}

/** Interpolants through the same points: smoothness against overshoot. */
export function InterpolantsCompared() {
  const t = useTokens()
  const { values, set } = useParams({ focus: 'PCHIP' as MethodName })
  const focus = values.focus
  const [pointsXY, setPoints] = useState<[number, number][]>(START)
  const sorted = useMemo(() => [...pointsXY].sort((a, b) => a[0] - b[0]), [pointsXY])
  const px = useMemo(() => sorted.map((p) => p[0]), [sorted])
  const py = useMemo(() => sorted.map((p) => p[1]), [sorted])
  const distinct = sorted.every((p, i) => i === 0 || p[0] > (sorted[i - 1]?.[0] ?? -Infinity))
  const curves = useMemo(
    () => (distinct ? METHODS.map((m) => ({ m, ...interpolate(m, px, py) })) : null),
    [px, py, distinct],
  )
  const chosen = curves?.find((c) => c.m === focus)
  const overshoot = chosen ? Math.max(...chosen.f) - Math.max(...py) : NaN
  const colours = [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5]
  const buildF = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            (curves ?? []).map((c, i) => ({
              name: c.m,
              x: GRID_X,
              y: c.f,
              colour: colours[i] ?? t.fg,
              width: c.m === focus ? 3 : 1,
            })),
          ),
          points([{ name: 'points', x: px, y: py, colour: t.fg, size: 8 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 10] }, y: { label: 'f(x)', limits: [-1, 7] } },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [curves, focus, px, py, t],
  )
  const buildD2 = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            chosen === undefined
              ? []
              : [{ name: `${focus}: f″(x)`, x: GRID_X, y: chosen.d2, colour: colours[METHODS.indexOf(focus)] ?? t.fg }],
          ),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 10] }, y: { label: 'f″(x)' }, legend: false },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [chosen, focus, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Six interpolants through the same points"
      purpose="Cubic splines are C² but overshoot between points; PCHIP and Akima give up the continuous second derivative to stay within the data's shape."
      controls={
        <Select
          label="show the second derivative of"
          value={focus}
          options={METHODS.map((m) => ({ value: m, label: m }))}
          onChange={(v) => set({ focus: v })}
        />
      }
      readouts={[
        { label: 'overshoot above the highest point', value: formatValue(overshoot) },
        ...(distinct ? [] : [{ label: 'note', value: 'two points share an x; interpolants need distinct x' }]),
      ]}
      caption="omai-engine's interp1d (linear), cubicSpline (natural and not-a-knot), pchip, akima and lagrange (the degree-6 polynomial, evaluated with polyval). Drag the points. The chosen interpolant is drawn thick, the others thin. Put two neighbours at the same height: the cubic splines bulge between them, PCHIP stays flat. The lower panel shows the chosen interpolant's f″: continuous for the cubic splines, zero for linear, jumps at the knots for PCHIP and Akima. The degree-6 polynomial swings far outside the data."
    >
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 300}
          narrowAspect={1.3}
          build={buildF}
          overlay={
            <DraggablePoints
              points={pointsXY}
              onChange={(p) =>
                setPoints(
                  p.map(([x, y]): [number, number] => [Math.min(10, Math.max(0, x)), Math.min(7, Math.max(-1, y))]),
                )
              }
            />
          }
        />
        <ResponsiveChart aspect={720 / 160} narrowAspect={2.2} build={buildD2} />
      </div>
    </FigureFrame>
  )
}

const LOG_LAMBDA_X = toFlat(linspace(-4, 5, 91))
const TRUTH = GRID_X.map((v) => Math.sin(v) + 0.3 * Math.cos(3 * v))
const N_DATA = 100
const DATA_X = toFlat(uniform(keyFromPath(SEED, 'pspline', 'x'), [N_DATA], { low: 0, high: 10 }))
const DATA_E = toFlat(mul(0.35, normal(keyFromPath(SEED, 'pspline', 'e'), [N_DATA])) as Tensor)
const DATA_Y = DATA_X.map((v, i) => Math.sin(v) + 0.3 * Math.cos(3 * v) + (DATA_E[i] ?? 0))

/**
 * A P-spline fit at one λ: omai-engine's ps basis (cubic B-splines with a second-difference penalty), solved by the
 * GAM module's penalised least squares, with its GCV score and pointwise standard errors.
 */
function psplineFit(segments: number, lambda: number) {
  const basis = ps(DATA_X, { k: segments + 3, range: [0, 10] })
  const p = basis.X.shape[1] ?? 0
  const S = Float64Array.from(toFlat(basis.penalties[0] as Tensor), (v) => lambda * v)
  const g = gram(
    Float64Array.from(toFlat(basis.X)),
    N_DATA,
    p,
    new Float64Array(N_DATA).fill(1),
    Float64Array.from(DATA_Y),
  )
  const sol = solvePenalised(g, S)
  return { basis, p, sol, gcv: gcvScore(sol, N_DATA), sigma2: sol.rss / (N_DATA - sol.edfTotal) }
}

/** P-spline smoothing against λ, with the GCV curve that chooses it. */
export function PsplineSmoothing() {
  const t = useTokens()
  const { values, set } = useParams({ logLambda: 0, segments: 20, showBasis: false as boolean })
  const { logLambda, showBasis } = values
  const segments = Math.round(values.segments)
  const fit = useMemo(() => psplineFit(segments, 10 ** logLambda), [segments, logLambda])
  const gcv = useMemo(() => LOG_LAMBDA_X.map((l) => psplineFit(segments, 10 ** l).gcv), [segments])
  const best = gcv.reduce((b, v, i) => (v < (gcv[b] ?? Infinity) ? i : b), 0)
  const curve = useMemo(() => {
    const B = fit.basis.evaluate(GRID_X)
    const beta = tensor(Array.from(fit.sol.beta))
    const f = toFlat(matmul(B, beta) as Tensor)
    // Var f(x) = b(x)ᵀ V b(x), with V the posterior covariance of the coefficients.
    const V = reshape(tensor(Array.from(posteriorCovariance(fit.sol, fit.p, fit.sigma2))), [fit.p, fit.p])
    const se = toFlat(sum(mul(matmul(B, V), B), 1) as Tensor).map(Math.sqrt)
    const coefficients = Array.from(fit.sol.beta)
    const rows = toArray(B) as number[][]
    const scaled = showBasis ? coefficients.map((c, j) => rows.map((r) => (r[j] ?? 0) * c)) : []
    return { f, lo: f.map((v, i) => v - 2 * (se[i] ?? 0)), hi: f.map((v, i) => v + 2 * (se[i] ?? 0)), scaled }
  }, [fit, showBasis])
  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([{ x: GRID_X, lower: curve.lo, upper: curve.hi, name: '± 2 se', colour: t.tab0, opacity: 0.2 }]),
          lines([
            ...curve.scaled.map((y, j) => ({ name: `c${j}B${j}(x)`, x: GRID_X, y, colour: t.tab3, width: 0.75 })),
            { name: 'fit', x: GRID_X, y: curve.f, colour: t.tab0 },
            { name: 'truth', x: GRID_X, y: TRUTH, colour: t.tab2, dash: 'dashed' },
          ]),
          points([{ name: 'data', x: DATA_X, y: DATA_Y, colour: t.muted, size: 4 }]),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: [0, 10] },
          y: { label: 'y', limits: [-2.5, 2.5] },
          legend: !showBasis,
        },
      ),
    [curve, showBasis, t],
  )
  const buildGcv = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'GCV(λ)', x: LOG_LAMBDA_X, y: gcv, colour: t.tab1 }]),
          points([{ name: 'minimum', x: [LOG_LAMBDA_X[best] ?? NaN], y: [gcv[best] ?? NaN], colour: t.fg, size: 9 }]),
        ],
        { figure: fig, x: { label: 'log₁₀ λ', limits: [-4, 5] }, y: { label: 'GCV' }, legend: false },
      ),
    [gcv, best, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="P-spline smoothing against λ"
      purpose="A P-spline penalises second differences of neighbouring B-spline coefficients; λ moves the fit from interpolating noise to a straight line, and GCV picks a λ in between."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · smoother" columns={2}>
            <NumberField
              label="log₁₀ λ"
              value={logLambda}
              onChange={(v) => set({ logLambda: v })}
              min={-4}
              max={5}
              step={0.05}
            />
            <NumberField
              label="segments"
              value={segments}
              onChange={(v) => set({ segments: v })}
              min={5}
              max={40}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · reveal">
            <Toggle label="scaled B-splines cⱼBⱼ(x)" value={showBasis} onChange={(v) => set({ showBasis: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'effective degrees of freedom', value: formatValue(fit.sol.edfTotal) },
        { label: 'GCV', value: formatValue(fit.gcv) },
        { label: 'σ̂', value: formatValue(Math.sqrt(fit.sigma2)) },
        { label: 'GCV-optimal log₁₀ λ', value: formatValue(LOG_LAMBDA_X[best] ?? NaN) },
      ]}
      caption="omai-engine's ps basis (cubic B-splines with a second-difference penalty) fitted by the GAM module's gram and solvePenalised, scored by gcvScore, with ± 2 standard errors from posteriorCovariance; 100 seeded noisy points. Drag the vertical line on the GCV curve (or type log λ). Small λ gives a wiggly fit with many effective degrees of freedom; large λ flattens it towards a line, which the second-difference penalty leaves unpenalised. Once there are enough segments, adding more barely changes the fit: the penalty, not the knots, sets the smoothness."
    >
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={buildFit} />
        <ResponsiveChart
          aspect={720 / 170}
          narrowAspect={2}
          build={buildGcv}
          overlay={
            <DraggableLine
              axis="x"
              value={logLambda}
              onChange={(v) => set({ logLambda: v })}
              min={-4}
              max={5}
              step={0.05}
              label="λ"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
