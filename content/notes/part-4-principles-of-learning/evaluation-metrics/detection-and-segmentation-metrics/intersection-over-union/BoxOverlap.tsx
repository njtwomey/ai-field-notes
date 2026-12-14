import { useCallback, useMemo, useState } from 'react'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, DraggablePoints, FigureFrame, inBox, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { overlap, type Box } from '../_shared/boxes'

type Vec = [number, number]
const VIEW: [number, number] = [0, 12]
const DX = toFlat(linspace(-8, 8, 161))
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const box = (c: Vec, s: Vec): Box => [c[0] - s[0] / 2, c[1] - s[1] / 2, c[0] + s[0] / 2, c[1] + s[1] / 2]
const TRUTH_SIZE: Vec = [4, 4]

const outline = (name: string, b: Box, style: Partial<Curve>): Curve => ({
  name,
  x: [b[0], b[2], b[2], b[0], b[0]],
  y: [b[1], b[1], b[3], b[3], b[1]],
  width: 2,
  ...style,
})
const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2, t.tab3][k] ?? t.fg

/**
 * A ground-truth box and a predicted box, both draggable. The readouts compare IoU with GIoU, DIoU and CIoU; the lower
 * chart sweeps the prediction horizontally to show that IoU is flat at 0 once the boxes separate, while the variants
 * still change and so still give a gradient.
 */
export function BoxOverlap() {
  const tk = useTokens()
  const [truthCentre, setTruthCentre] = useState<Vec>([4.5, 5])
  const [predCentre, setPredCentre] = useState<Vec>([6.5, 6.5])
  const [predSize, setPredSize] = useState<Vec>([4, 5])

  const truth = box(truthCentre, TRUTH_SIZE)
  const pred = box(predCentre, predSize)
  const o = overlap(pred, truth)

  const sweep = useMemo(() => {
    const t = box(truthCentre, TRUTH_SIZE)
    const rows = DX.map((d) => overlap(box([truthCentre[0] + d, predCentre[1]], predSize), t))
    return (['iou', 'giou', 'diou', 'ciou'] as const).map((key) => rows.map((r) => r[key]))
  }, [truthCentre, predCentre, predSize])

  const offset = predCentre[0] - truthCentre[0]

  const buildScene = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            outline('ground truth', truth, { colour: tk.tab0 }),
            outline('prediction', pred, { colour: tk.tab1 }),
            outline('enclosing box $C$', o.enclosing, { colour: tk.muted, width: 1, opacity: 0.7, dash: 'dashed' }),
            {
              x: [truthCentre[0], predCentre[0]],
              y: [truthCentre[1], predCentre[1]],
              colour: tk.muted,
              width: 1,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: '$x$', limits: VIEW }, y: { label: '$y$', limits: VIEW } },
      ),
    [truth, pred, o.enclosing, truthCentre, predCentre, tk],
  )

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            ['IoU', 'GIoU', 'DIoU', 'CIoU'].map((name, k) => ({
              name,
              x: DX,
              y: sweep[k],
              colour: slotColour(tk, k),
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'horizontal offset of the prediction', limits: [-8, 8] },
          y: { label: 'score', limits: [-1, 1] },
        },
      ),
    [sweep, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="IoU and its variants"
      caption="Drag the prediction's centre or its top-right corner, or the ground truth's centre. The ground truth is blue and the prediction orange. The dashed box is $C$, the smallest box enclosing both, and the grey line joins the two centres. The second chart moves the prediction horizontally with its current size and height: IoU is flat at 0 once the boxes stop overlapping, so it gives no gradient, while GIoU, DIoU and CIoU keep falling with distance. Drag the pink line on the second chart to set the offset; the box handles take their box colours."
      readouts={[
        { label: 'IoU', value: formatNumber(o.iou) },
        { label: 'GIoU', value: formatNumber(o.giou) },
        { label: 'DIoU', value: formatNumber(o.diou) },
        { label: 'CIoU', value: formatNumber(o.ciou) },
        { label: 'intersection / union', value: `${formatNumber(o.intersection)} / ${formatNumber(o.union)}` },
        { label: 'aspect term αv', value: formatNumber(o.alpha * o.v) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div className="mx-auto w-full max-w-md min-w-0">
          <ResponsiveChart
            square
            build={buildScene}
            overlay={
              <>
                <DraggablePoints
                  points={[predCentre]}
                  constrain={inBox([1, 11], [1, 11])}
                  onChange={(pts) => {
                    const p = pts[0]
                    if (p) setPredCentre([p[0], p[1]])
                  }}
                  colour={tk.tab1}
                  labels={['prediction centre']}
                />
                <DraggablePoints
                  points={[[pred[2], pred[3]]]}
                  onChange={(pts) => {
                    const p = pts[0]
                    if (p)
                      setPredSize([
                        clamp(2 * (p[0] - predCentre[0]), 0.5, 10),
                        clamp(2 * (p[1] - predCentre[1]), 0.5, 10),
                      ])
                  }}
                  shape="square"
                  colour={tk.tab1}
                  labels={['prediction corner']}
                />
                <DraggablePoints
                  points={[truthCentre]}
                  constrain={inBox([2, 10], [2, 10])}
                  onChange={(pts) => {
                    const p = pts[0]
                    if (p) setTruthCentre([p[0], p[1]])
                  }}
                  colour={tk.tab0}
                  labels={['ground-truth centre']}
                />
              </>
            }
          />
        </div>
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 340}
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={tk.tab4}
              axis="x"
              value={offset}
              onChange={(d) => setPredCentre([clamp(truthCentre[0] + d, 1, 11), predCentre[1]])}
              min={-8}
              max={8}
              label="offset"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
