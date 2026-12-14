import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bsplineRow, evaluate, makeBasis, penalise, smooth } from './splines'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'

const N = 80
const NOISE = 0.3
const GRID = toFlat(linspace(0, 1, 161))
/** The true curve oscillates faster as x grows, so evenly spaced knots are not the best placement. */
const truth = (x: number) => Math.sin(4 * Math.PI * x * x)
const even = (k: number) => Array.from({ length: k }, (_, i) => (i + 1) / (k + 1))

type Props = {
  /** Number of interior knots at the start, evenly spaced. */
  initialKnots?: number
  /** Knots can be dragged and their number changed. Otherwise they stay evenly spaced. */
  draggable?: boolean
  /** Starting log₁₀ λ. The slider runs from −9 (no penalty to speak of) to 1 (a straight line). */
  initialLogLambda?: number
}

export function SplineExplorer({ initialKnots = 4, draggable = true, initialLogLambda = -9 }: Props) {
  const t = useTokens()
  const [knots, setKnots] = useState(() => even(initialKnots))
  const { values: state, set } = useParams({ logLambda: initialLogLambda, showBasis: false as boolean, seed: 4 })

  const data = useMemo(() => {
    const r = new Generator(keyFromPath(0, state.seed))
    const x = Array.from({ length: N }, () => item(r.uniform([])))
    return { x, y: x.map((xi) => truth(xi) + NOISE * item(r.normal([]))) }
  }, [state.seed])

  const basis0 = useMemo(() => makeBasis(data.x, knots, 0, 1), [data, knots])
  const smoother = useMemo(() => penalise(basis0, 10 ** state.logLambda), [basis0, state.logLambda])
  const fit = useMemo(() => smooth(smoother, data.y), [smoother, data])
  const curve = useMemo(() => evaluate(smoother, fit.coef, GRID), [smoother, fit])
  const rss = data.y.reduce((s, y, i) => s + (y - fit.fitted[i]) ** 2, 0)
  // Mean squared distance between the fit and the true curve: what knot placement should make small.
  const error = curve.reduce((s, v, i) => s + (v - truth(GRID[i])) ** 2, 0) / GRID.length
  const gcv = (N * rss) / (N - smoother.edf) ** 2

  // Each basis function scaled by its coefficient: the fit is their sum. Drawn as one muted NaN-broken curve.
  const basis = useMemo(() => {
    if (!state.showBasis) return null
    const rows = GRID.map((g) => bsplineRow(g, smoother.knots, smoother.degree))
    return {
      x: fit.coef.flatMap(() => [...GRID, NaN]),
      y: fit.coef.flatMap((c, j) => [...rows.map((row) => c * row[j]), NaN]),
    }
  }, [state.showBasis, smoother, fit])

  const moveKnot = (i: number) => (x: number) =>
    setKnots((ks) => ks.map((v, j) => (j === i ? Math.min(Math.max(x, 0.02), 0.98) : v)))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: t.tab0 }]),
          lines([
            { name: 'true curve', x: GRID, y: GRID.map(truth), colour: t.tab2, dash: 'dashed' },
            { name: 'spline fit', x: GRID, y: curve, colour: t.tab1 },
            ...(basis ? [{ ...basis, colour: t.muted, width: 1 }] : []),
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$y$', limits: [-2, 2] } },
      ),
    [data, curve, basis, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={draggable ? 'Knots and smoothing' : 'Smoothing parameter and effective degrees of freedom'}
      caption={
        draggable
          ? 'A cubic B-spline (orange) fitted by penalised least squares to the data (blue); the true curve is dashed green. Drag the vertical knot lines, or change their number. The true curve oscillates faster on the right, so moving knots there improves the fit with the same number of parameters. Raising $\\lambda$ penalises curvature and lowers the effective degrees of freedom below the basis size; the largest $\\lambda$ leaves a straight line, 2 degrees of freedom.'
          : 'Twenty evenly spaced knots, more than the data need, with a curvature penalty $\\lambda$; the spline fit is orange, the data blue and the true curve dashed green. Small $\\lambda$ interpolates the noise; large $\\lambda$ flattens the fit towards a straight line. The effective degrees of freedom, the trace of the smoother matrix, falls continuously from the basis size to 2. Generalised cross-validation (GCV) is smallest at an intermediate $\\lambda$.'
      }
      controls={
        <>
          <NumberField
            label="$\log_{10} \lambda$"
            value={state.logLambda}
            onChange={(v) => set({ logLambda: v })}
            min={-9}
            max={1}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <Toggle label="show scaled basis functions" value={state.showBasis} onChange={(v) => set({ showBasis: v })} />
          <NumberField label="seed" integer value={state.seed} onChange={(v) => set({ seed: v })} min={0} />
          {draggable && (
            <NumberField
              label="interior knots"
              integer
              value={knots.length}
              onChange={(k) => setKnots(even(k))}
              min={1}
              max={10}
              ladder={[1, 3, 5, 10]}
            />
          )}
        </>
      }
      readouts={[
        { label: 'basis size', value: String(smoother.A.length) },
        { label: 'effective df', value: formatNumber(smoother.edf) },
        { label: 'RSS', value: formatNumber(rss) },
        { label: 'GCV', value: formatNumber(gcv) },
        { label: 'error against true curve', value: formatNumber(error) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          draggable ? (
            <>
              {knots.map((k, i) => (
                <DraggableLine
                  colour={t.tab3}
                  key={i}
                  axis="x"
                  value={k}
                  onChange={moveKnot(i)}
                  min={0.02}
                  max={0.98}
                  label="knot"
                />
              ))}
            </>
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
