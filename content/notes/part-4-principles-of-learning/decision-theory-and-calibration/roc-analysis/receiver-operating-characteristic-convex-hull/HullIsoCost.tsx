import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { expectedCost, lineInSquare, rocExample } from '../../_shared/rocExample'
import type { Point } from '../../_shared/calibration'

const HANDLE = chain(onGrid(0.005, 0.005), inBox([0, 1], [0, 1]))

/**
 * ROC space with an empirical ROC curve, its convex hull, and an iso-cost line whose slope is
 * m = (1 − π) c_FP / (π c_FN). The reader drags the line (it passes through the handle); the optimal iso-cost line
 * touches the hull at the vertex with the least expected cost.
 */
export function HullIsoCost() {
  const { values: state, set } = useParams({ pi: 0.3, logRatio: 1, at: 0.5, atY: 0.5 })

  const data = useMemo(() => rocExample(), [])
  const cfp = 1
  const cfn = 2 ** state.logRatio
  const m = ((1 - state.pi) * cfp) / (state.pi * cfn)

  const best = useMemo(() => {
    let k = 0
    data.hull.forEach((p, i) => {
      if (expectedCost(p, state.pi, cfp, cfn) < expectedCost(data.hull[k], state.pi, cfp, cfn)) k = i
    })
    return data.hull[k]
  }, [data, state.pi, cfn])

  const point: Point = [state.at, state.atY]
  const dragged = lineInSquare(point, m)
  const optimal = lineInSquare(best, m)

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'chance', x: [0, 1], y: [0, 1], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            {
              name: 'ROC curve',
              x: data.curve.map((p) => p[0]),
              y: data.curve.map((p) => p[1]),
              colour: t.tab0,
              width: 2,
            },
            {
              name: 'convex hull',
              x: data.hull.map((p) => p[0]),
              y: data.hull.map((p) => p[1]),
              colour: t.tab1,
              width: 2,
              dash: 'dashed',
            },
            { name: 'your iso-cost line', x: dragged.x, y: dragged.y, colour: t.tab2, width: 2 },
            { name: 'optimal iso-cost line', x: optimal.x, y: optimal.y, colour: t.fg, width: 2 },
          ]),
          points([
            { name: 'optimal vertex', x: [best[0]], y: [best[1]], colour: t.fg },
            {
              x: [state.at],
              y: [state.atY],
              symbol: 'none',
              labels: ['iso-cost line'],
              labelOffset: [6, -12],
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'false-positive rate', limits: [0, 1] },
          y: { label: 'true-positive rate', limits: [0, 1] },
        },
      ),
    [data, dragged, optimal, best, state.at, state.atY, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Iso-cost lines touch the ROC convex hull"
      caption="The stepped blue line is the empirical ROC curve of 25 positives and 25 negatives; the orange dashed polygon is its convex hull. Every point on a straight line of slope $m = (1 - \pi) c_{\mathrm{FP}} / (\pi c_{\mathrm{FN}})$ has the same expected cost. Drag the handle to slide your iso-cost line (green); costs fall towards the top left. The lowest-cost line that still touches an achievable point is the ink line, and it meets the hull at a vertex (ink point). Change the prevalence $\pi$ or the cost ratio and the slope, and the optimal vertex, change."
      controls={
        <>
          <NumberField
            label="prevalence $\pi$"
            value={state.pi}
            onChange={(v) => set({ pi: v })}
            min={0.05}
            max={0.95}
            step={0.01}
          />
          <NumberField
            label="$\log_2(c_{\mathrm{FN}} / c_{\mathrm{FP}})$"
            value={state.logRatio}
            onChange={(v) => set({ logRatio: v })}
            min={-4}
            max={4}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'slope $m$', value: formatNumber(m) },
        { label: 'cost on your line', value: formatNumber(expectedCost(point, state.pi, cfp, cfn)) },
        { label: 'optimal vertex (FPR, TPR)', value: `(${formatNumber(best[0])}, ${formatNumber(best[1])})` },
        { label: 'least cost', value: formatNumber(expectedCost(best, state.pi, cfp, cfn)) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[point]}
              constrain={HANDLE}
              colour={t.tab3}
              labels={['iso-cost line']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ at: p[0], atY: p[1] })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
