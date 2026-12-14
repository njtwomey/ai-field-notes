import { useCallback, useMemo, useState } from 'react'
import { hausdorffDistance } from 'omai-engine/metrics'
import { cdist } from 'omai-engine/numerics/geometry'
import { quantile } from 'omai-engine/stats'
import { item, mean, min, toFlat } from 'omai-engine/tensor'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, inBox, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec = [number, number]
const N = 40
const VIEW: [number, number] = [0, 12]

const ring = (cx: number, cy: number, rx: number, ry: number): Vec[] =>
  Array.from({ length: N }, (_, i) => {
    const t = (2 * Math.PI * i) / N
    return [cx + rx * Math.cos(t), cy + ry * Math.sin(t)]
  })

const TRUTH = ring(6, 6, 3, 3)
const PRED = ring(6.3, 5.8, 3.2, 2.8)

/** Distance from each point of A to its nearest point of B. */
const nearest = (a: Vec[], b: Vec[]) => toFlat(min(cdist(a, b), 1))
const directed = (a: Vec[], b: Vec[]) => hausdorffDistance(a, b, { directed: true }).estimate.value

/**
 * Ground-truth and predicted boundaries, with one extra predicted point that can be dragged away. The Hausdorff
 * distance follows the worst point; the 95th-percentile distance and the average surface distance barely move.
 */
export function OutlierSensitivity() {
  const tk = useTokens()
  const [stray, setStray] = useState<Vec>([6.3, 8.6])

  const r = useMemo(() => {
    const pred = [...PRED, stray]
    const both = [...nearest(TRUTH, pred), ...nearest(pred, TRUTH)]
    return {
      hAB: directed(TRUTH, pred),
      hBA: directed(pred, TRUTH),
      hd95: quantile(both, 0.95),
      assd: item(mean(both)),
      pred,
    }
  }, [stray])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'ground-truth boundary',
              x: TRUTH.map((v) => v[0]),
              y: TRUTH.map((v) => v[1]),
              colour: tk.tab0,
            },
            { name: 'predicted boundary', x: r.pred.map((v) => v[0]), y: r.pred.map((v) => v[1]), colour: tk.tab1 },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { limits: VIEW }, y: { limits: VIEW } },
      ),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One stray point sets the Hausdorff distance"
      caption="Two boundaries: the ground truth and a close prediction, plus one extra predicted point that can be dragged. The Hausdorff distance is the largest distance from any point of either boundary to the other, so it jumps as soon as the stray point leaves the ring. The 95th-percentile Hausdorff distance and the average symmetric surface distance use the whole distribution of distances and barely change."
      readouts={[
        { label: 'h(truth → prediction)', value: formatNumber(r.hAB) },
        { label: 'h(prediction → truth)', value: formatNumber(r.hBA) },
        { label: 'Hausdorff distance', value: formatNumber(Math.max(r.hAB, r.hBA)) },
        { label: 'HD95', value: formatNumber(r.hd95) },
        { label: 'average surface distance', value: formatNumber(r.assd) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[stray]}
              constrain={inBox([0.5, 11.5], [0.5, 11.5])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setStray([p[0], p[1]])
              }}
              colour={tk.tab2}
              labels={['stray point']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
