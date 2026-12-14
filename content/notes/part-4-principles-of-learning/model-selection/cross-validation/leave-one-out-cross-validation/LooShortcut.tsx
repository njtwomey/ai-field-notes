import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { crossValPredict, leaveOneOut } from 'omai-engine/learn/model-selection'
import { meanSquaredError } from 'omai-engine/metrics'
import { linspace, reshape, tensor, toFlat } from 'omai-engine/tensor'
import { fmt } from '../_shared/figure'
import { freshSineSample, psplineEstimator, psplineFit, sineSample, truth } from '../_shared/problems'

const GRID = toFlat(linspace(-1, 1, 201))
const TRUTH = GRID.map(truth)
const NOISE = 0.3
const snap = (v: number) => Number((Math.round(v / 0.01) * 0.01).toFixed(2))
const BOX = inBox([-1, 1], [-2.5, 2.5])

/**
 * Leave-one-out for a P-spline smoother: one movable point, the fits with and without it, its ordinary and
 * leave-one-out residuals and its leverage; and the leave-one-out error of the whole sample beside the true error.
 */
export function LooShortcut() {
  const t = useTokens()
  const { values, set } = useParams({ n: 20, logLambda: -1, px: 0.95, py: -0.6 })
  const { n, logLambda, px, py } = values
  const base = useMemo(() => sineSample(['loo-shortcut', 'data'], n, NOISE), [n])
  const fresh = useMemo(() => freshSineSample(['loo-shortcut/fresh'], NOISE, 1000), [])
  const v = useMemo(() => {
    const lambda = 10 ** logLambda
    const xs = Float64Array.from([...base.x, px])
    const ys = Float64Array.from([...base.y, py])
    // The full fit gives the fitted values, leverages and degrees of freedom; the leave-one-out refits run through
    // omai's splitter on the same smoother.
    const full = psplineFit(xs, ys, lambda)
    const without = psplineFit(base.x, base.y, lambda)
    const all = { x: reshape(tensor(Array.from(xs)), [n + 1, 1]), y: tensor(Array.from(ys)) }
    const outOfFold = toFlat(crossValPredict(psplineEstimator(lambda), all, { cv: leaveOneOut() }))
    return {
      curveWith: Array.from(full.predict(GRID)),
      curveWithout: Array.from(without.predict(GRID)),
      fittedProbe: full.fitted[n],
      looProbe: outOfFold[n],
      leverage: Array.from(full.leverage),
      xs: Array.from(xs),
      loo: meanSquaredError(all.y, outOfFold).estimate.value,
      train: meanSquaredError(all.y, Array.from(full.fitted)).estimate.value,
      trueError: meanSquaredError(fresh.data.y, Array.from(full.predict(fresh.x))).estimate.value,
      edf: full.edf,
    }
  }, [base, fresh, logLambda, px, py, n])
  const ordinary = py - v.fittedProbe
  const looResidual = py - v.looProbe
  const h = v.leverage[n]
  const buildFits = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'sin(πx)', x: GRID, y: TRUTH, colour: t.muted, dash: 'dashed', width: 1, opacity: 0.7 }]),
          points([{ name: 'data', x: Array.from(base.x), y: Array.from(base.y), colour: t.tab0 }]),
          lines([
            { name: 'fit with the point', x: GRID, y: v.curveWith, colour: t.tab1 },
            { name: 'fit without the point', x: GRID, y: v.curveWithout, colour: t.tab2, dash: 'dashed' },
            {
              name: 'leave-one-out residual',
              x: [px + 0.02, px + 0.02],
              y: [py, v.looProbe],
              colour: t.tab7,
              width: 3,
            },
            { name: 'ordinary residual', x: [px - 0.02, px - 0.02], y: [py, v.fittedProbe], colour: t.fg, width: 3 },
          ]),
          // The label sits on the side of the point away from the nearer edge, so it is not cut at x = 1.
          points([
            px > 0
              ? {
                  x: [px],
                  y: [py],
                  symbol: 'none',
                  labels: ['moved point'],
                  labelPosition: 'left' as const,
                  labelOffset: [-8, -12],
                }
              : { x: [px], y: [py], symbol: 'none', labels: ['moved point'], labelOffset: [8, -12] },
          ]),
        ],
        {
          figure: fig,
          title: 'fits with and without the moved point',
          x: { label: 'x', limits: [-1.05, 1.05] },
          y: { label: 'y', limits: [-2.5, 2.5] },
        },
      ),
    [base, v, px, py, t],
  )
  const buildLeverage = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'leverage', x: v.xs.slice(0, n), y: v.leverage.slice(0, n), colour: t.tab0 }]),
          points([{ name: 'moved point', x: [px], y: [h], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          title: 'leverage of each point',
          x: { label: 'x', limits: [-1.05, 1.05] },
          y: { label: 'leverage Sᵢᵢ', limits: [0, 1] },
        },
      ),
    [v, n, px, h, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Leave-one-out residuals from one fit"
      controls={
        <>
          <NumberField
            label="other points n"
            value={n}
            onChange={(x) => set({ n: x })}
            min={8}
            max={80}
            integer
            ladder={[10, 20, 40]}
          />
          <NumberField
            label="log₁₀ penalty λ"
            value={logLambda}
            onChange={(x) => set({ logLambda: x })}
            min={-4}
            max={2}
            step={0.1}
          />
          <NumberField
            label="moved point, x"
            value={px}
            onChange={(x) => set({ px: x })}
            min={-1}
            max={1}
            step={0.01}
          />
          <NumberField
            label="moved point, y"
            value={py}
            onChange={(x) => set({ py: x })}
            min={-2.5}
            max={2.5}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'ordinary residual', value: fmt(ordinary) },
        { label: 'leave-one-out residual (refit)', value: fmt(looResidual) },
        { label: 'leverage Sᵢᵢ', value: fmt(h) },
        { label: 'ordinary ÷ (1 − Sᵢᵢ)', value: fmt(ordinary / (1 - h)) },
        { label: 'training error', value: fmt(v.train) },
        { label: 'leave-one-out error', value: fmt(v.loo) },
        { label: 'true error', value: fmt(v.trueError) },
        { label: 'effective degrees of freedom', value: fmt(v.edf) },
      ]}
      caption="A P-spline smoother (cubic B-splines on 15 equal intervals of $[-1, 1]$, second-difference penalty $\lambda$) is fitted to $n$ points of $y = \sin(\pi x) + 0.3\varepsilon$ (blue; the grey dashed curve is $\sin(\pi x)$) and one more point that can be dragged. Left: the fit with the moved point (orange, solid) and the fit refitted without it (green, dashed); the ink segment is the moved point's ordinary residual, the red one its leave-one-out residual, to the dashed fit. Right: the leverage $S_{ii}$ of every point (blue), the moved one in ink. The leave-one-out residual equals the ordinary residual divided by $1 - S_{ii}$, so a point with high leverage, at the edge of the data or where the penalty is light, is predicted much worse without itself than its ordinary residual suggests. The readouts give the leave-one-out error of all $n + 1$ points beside the training error and the true error, measured on 1,000 fresh points."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={360 / 280}
          build={buildFits}
          overlay={
            <DraggablePoints
              points={[[px, py]]}
              labels={['moved point']}
              colour={t.tab3}
              constrain={BOX}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ px: snap(p[0]), py: snap(p[1]) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={360 / 280} build={buildLeverage} />
      </div>
    </FigureFrame>
  )
}
