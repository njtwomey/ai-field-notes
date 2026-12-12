import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, histogram, lines, points } from 'omai-render/charts'
import { extentOf, niceRange, padRange, unionRange, type Figure, type Range } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  basisSize,
  crossProduct,
  demmlerReinsch,
  derivativePenalty,
  designMatrix,
  times,
  transposeTimes,
  uniformKnots,
} from '../_shared/core-smoothing'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Order = '1' | '2' | '3'
const ORDER_OPTIONS = [
  { value: '1' as const, label: "f'" },
  { value: '2' as const, label: "f''" },
  { value: '3' as const, label: "f'''" },
]
const PRIME = { '1': '′', '2': '″', '3': '‴' }
const GRID = toFlat(linspace(0, 1, 201))
/** Five equal intervals on [0, 1]: eight cubic B-splines. */
const KNOTS = uniformKnots(5, 0, 1)
const P = basisSize(KNOTS)

/** Greville abscissa of B-spline k: the mean of its interior knots, where it peaks for equally spaced knots. */
const greville = (t: number[], k: number, q = 3) => t.slice(k + 1, k + q + 1).reduce((a, b) => a + b, 0) / q

/** A y range that only grows, so the axis holds the union of every range shown. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}
const fitRange = (ys: number[]): Range => niceRange(padRange(extentOf(ys) ?? [-1, 1], 0.04))

/** Several curves on the grid as one NaN-broken curve, so they share one legend entry. */
const joined = (ys: number[][]) => ({
  x: ys.flatMap((_, i) => (i === 0 ? GRID : [NaN, ...GRID])),
  y: ys.flatMap((y, i) => (i === 0 ? y : [NaN, ...y])),
})

/** Eight cubic B-splines, their m-th derivatives and the penalty matrix S_kl = ∫ B_k^(m) B_l^(m) dx. */
export function PenaltyMatrix() {
  const { values: state, set } = useParams({ order: '2' as Order, k: 4 })
  const { order, k } = state
  const tk = useTokens()
  const m = Number(order)
  const t = KNOTS
  const p = P
  const basisValues = useMemo(() => designMatrix(GRID, t), [t])
  const derivs = useMemo(() => designMatrix(GRID, t, 3, m), [t, m])
  const S = useMemo(() => derivativePenalty(t, 3, m, 0, 1), [t, m])
  const scale = Math.max(...S.flat().map(Math.abs))
  const idx = useMemo(() => Array.from({ length: p }, (_, i) => i + 1), [p])

  const basisLines = useCallback(
    (M: number[][]) => {
      const column = (j: number) => M.map((row) => row[j - 1])
      const others = idx.filter((j) => j !== k).map(column)
      return lines([
        { name: 'other B-splines', ...joined(others), colour: tk.muted, width: 1, opacity: 0.7 },
        { name: `B${k}`, x: GRID, y: column(k), colour: tk.tab0 },
      ])
    },
    [idx, k, tk],
  )
  const row = S[k - 1]
  const rank = p - m
  const rowSum = row.reduce((a, b) => a + b, 0)
  const derivRange = useHeldRange(fitRange(derivs.flat()))
  const surface = useMemo(
    () =>
      heatmap(
        S.map((r) => r.map((v) => v / scale)),
        {
          x: idx,
          y: idx,
          smooth: 'cells',
          ramp: [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
          range: [-1, 1],
          label: 'S_kl / max|S|',
        },
      ),
    [S, scale, idx, tk],
  )

  const buildValues = useCallback(
    (fig: Figure) =>
      cartesian([basisLines(basisValues)], {
        figure: fig,
        x: { label: 'x', limits: [0, 1] },
        y: { label: 'B_k(x)', limits: [0, 0.7] },
      }),
    [basisLines, basisValues],
  )
  const buildDerivs = useCallback(
    (fig: Figure) =>
      cartesian([basisLines(derivs)], {
        figure: fig,
        x: { label: 'x', limits: [0, 1] },
        y: { label: `B_k${PRIME[order]}(x)`, limits: derivRange },
      }),
    [basisLines, derivs, order, derivRange],
  )
  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian([surface, points([{ x: [k], y: [k], colour: tk.fg, symbol: 'diamond', size: 16 }])], {
        figure: fig,
        x: { label: 'l', limits: [0.5, p + 0.5] },
        y: { label: 'k', limits: [0.5, p + 0.5] },
      }),
    [surface, k, p, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="From basis functions to the penalty matrix"
      caption={
        <>
          Eight cubic B-splines on equally spaced knots over [0, 1] (left), their m-th derivatives (centre) and the
          penalty matrix S with entries ∫ B_k^(m) B_l^(m) dx, scaled by its largest entry (right). Drag the guide on the
          left chart, or use the slider, to pick a basis function. Each row of S sums to zero because a constant has no
          derivative, and S has rank p − m.
        </>
      }
      controls={
        <>
          <Choice
            label="penalised derivative"
            value={order}
            options={ORDER_OPTIONS}
            onChange={(v) => set({ order: v })}
          />
          <NumberField
            label="basis function k"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={P}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'S_kk', value: formatNumber(row[k - 1]) },
        { label: 'row sum of S', value: formatNumber(Math.abs(rowSum) < 1e-9 * scale ? 0 : rowSum) },
        { label: 'rank of S', value: `${rank} of ${p}` },
        { label: 'null space', value: m === 1 ? 'constants' : m === 2 ? 'lines' : 'quadratics' },
      ]}
    >
      <div className="grid gap-2 lg:grid-cols-3">
        <ResponsiveChart
          className="min-w-0"
          aspect={240 / 240}
          build={buildValues}
          overlay={
            <DraggableLine
              axis="x"
              value={greville(t, k - 1)}
              min={0}
              max={1}
              label={`B${k}`}
              onChange={(x) => {
                // Pick the basis function whose peak is nearest the pointer.
                const dist = idx.map((j) => Math.abs(greville(t, j - 1) - x))
                set({ k: dist.indexOf(Math.min(...dist)) + 1 })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={240 / 240} build={buildDerivs} />
        <ResponsiveChart className="min-w-0" aspect={240 / 240} build={buildMatrix} />
      </div>
    </FigureFrame>
  )
}

const N = 80
const K = 20
const truth = (x: number) => Math.sin(2 * Math.PI * x) + 0.6 * x

/** A penalised cubic spline in the Demmler–Reinsch basis: the fit, its m-th derivative and the shrinkage factors. */
export function PenaltyShrinkage() {
  const { values, set } = useParams({ order: '2' as Order, logLambda: -4, seed: 3 })
  const tk = useTokens()
  const m = Number(values.order)
  const lambda = 10 ** values.logLambda

  const data = useMemo(() => {
    const r = new Generator(keyFromPath(0, values.seed))
    const x = Array.from({ length: N }, () => item(r.uniform([])))
    return { x, y: x.map((xi) => truth(xi) + 0.3 * item(r.normal([]))) }
  }, [values.seed])
  const t = useMemo(() => uniformKnots(K, 0, 1), [])
  const B = useMemo(() => designMatrix(data.x, t), [data, t])
  const BtB = useMemo(() => crossProduct(B), [B])
  const S = useMemo(() => derivativePenalty(t, 3, m, 0, 1), [t, m])
  const dr = useMemo(() => demmlerReinsch(BtB, S), [BtB, S])
  // Coordinates of the data in the orthonormal Demmler–Reinsch basis: s = (B L⁻ᵀ U)ᵀ y.
  const s = useMemo(() => {
    const Bty = transposeTimes(B, data.y)
    return dr.toCoef[0].map((_, k) => dr.toCoef.reduce((acc, row, j) => acc + row[k] * Bty[j], 0))
  }, [B, data, dr])
  const gridB = useMemo(() => designMatrix(GRID, t), [t])
  const gridD = useMemo(() => designMatrix(GRID, t, 3, m), [t, m])

  // Null-space eigenvalues are zero up to round-off relative to the largest eigenvalue.
  const nullDim = dr.d.filter((d) => d < 1e-9 * dr.d[dr.d.length - 1]).length
  const shrink = dr.d.map((d, k) => (k < nullDim ? 1 : 1 / (1 + lambda * d)))
  const coefOf = (factors: number[]) =>
    times(
      dr.toCoef,
      s.map((v, k) => v * factors[k]),
    )
  const beta = coefOf(shrink)
  const limit = coefOf(shrink.map((_, k) => (k < nullDim ? 1 : 0)))
  const fitted = times(B, beta)
  const rss = data.y.reduce((acc, y, i) => acc + (y - fitted[i]) ** 2, 0)
  const penalty = dr.d.reduce((acc, d, k) => acc + (k < nullDim ? 0 : d) * (s[k] * shrink[k]) ** 2, 0)
  const edf = shrink.reduce((a, b) => a + b, 0)

  const ks = shrink.map((_, k) => k + 1)
  const limitCurve = times(gridB, limit)
  const fitCurve = times(gridB, beta)
  const derivCurve = times(gridD, beta)
  const derivRange = useHeldRange(fitRange(derivCurve))

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: tk.muted }]),
          lines([
            { name: 'λ → ∞ limit', x: GRID, y: limitCurve, colour: tk.tab1, dash: 'dashed' },
            { name: 'fit', x: GRID, y: fitCurve, colour: tk.tab0 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'y', limits: [-2, 2.5] } },
      ),
    [data, limitCurve, fitCurve, tk],
  )
  const buildDeriv = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: `f${PRIME[values.order]}`, x: GRID, y: derivCurve, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: 'x', limits: [0, 1] },
        y: { label: `f${PRIME[values.order]}(x)`, limits: derivRange },
      }),
    [derivCurve, values.order, derivRange, tk],
  )
  const buildShrink = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(ks, {
            bins: ks.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: shrink,
            name: '1 / (1 + λ d_k)',
            colour: tk.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          x: { label: 'k', limits: [0.5, ks.length + 0.5] },
          y: { label: 'shrinkage', limits: [0, 1] },
        },
      ),
    [ks, shrink, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The penalty as shrinkage"
      caption={
        <>
          Eighty noisy points and a penalised cubic spline with 23 basis functions. The centre chart shows the m-th
          derivative of the fit, whose squared integral is the penalty. The right chart shows the factor 1/(1 + λd_k) by
          which the fit shrinks each Demmler–Reinsch component, ordered from smoothest to wiggliest. The first m factors
          are always 1: those components span the polynomials of degree below m, which the penalty cannot see. As λ
          grows the fit tends to the dashed least-squares polynomial.
        </>
      }
      controls={
        <>
          <Choice
            label="penalised derivative"
            value={values.order}
            options={ORDER_OPTIONS}
            onChange={(v) => set({ order: v })}
          />
          <NumberField
            label="log₁₀ λ"
            value={values.logLambda}
            onChange={(v) => set({ logLambda: v })}
            min={-10}
            max={4}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'edf = Σ 1/(1 + λd_k)', value: formatNumber(edf) },
        { label: `∫ f${PRIME[values.order]}(x)² dx`, value: formatNumber(penalty) },
        { label: 'RSS', value: formatNumber(rss) },
        { label: 'zero eigenvalues d_k', value: String(nullDim) },
      ]}
    >
      <div className="grid gap-2 lg:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={240 / 250} build={buildFit} />
        <ResponsiveChart className="min-w-0" aspect={240 / 250} build={buildDeriv} />
        <ResponsiveChart className="min-w-0" aspect={240 / 250} build={buildShrink} />
      </div>
    </FigureFrame>
  )
}
