import { useCallback, useMemo } from 'react'
import { boxIou } from 'omai-engine/metrics'
import { toFlat } from 'omai-engine/tensor'
import { generateAnchors, type BoxCoords as Box } from 'omai-engine/vision'
import { bars, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, inBox, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { pyramidLevel } from '../_shared/detection'

const W = 1024
const H = 800
const LEVELS = [2, 3, 4, 5, 6]
const RATIOS = [0.5, 1, 2]
const PANEL = 330
const KEEP_CENTRE = inBox([0, W], [0, H])

type Seg = [number, number, number, number]
const outline = ([x0, y0, x1, y1]: Box): Seg[] => [
  [x0, y0, x1, y0],
  [x1, y0, x1, y1],
  [x1, y1, x0, y1],
  [x0, y1, x0, y0],
]
/** Segments as one NaN-broken curve. */
const segmentCurve = (segs: readonly Seg[]) => ({
  x: segs.flatMap(([x0, , x1]) => [x0, x1, Number.NaN]),
  y: segs.flatMap(([, y0, , y1]) => [y0, y1, Number.NaN]),
})

/**
 * The anchors of level k (area (32 · 2^(k−2))², ratios 1:2, 1:1, 2:1, sides rounded to whole pixels) centred on the
 * cell containing (cx, cy).
 */
function anchorsAt(k: number, cx: number, cy: number): Box[] {
  const stride = 2 ** k
  const col = Math.floor(cx / stride)
  const row = Math.floor(cy / stride)
  const x = (col + 0.5) * stride
  const y = (row + 0.5) * stride
  return generateAnchors([32 * 2 ** (k - 2)], RATIOS).map(([x0, y0, x1, y1]) => [x0 + x, y0 + y, x1 + x, y1 + y])
}

/** Which pyramid level handles a box: FPN's equation for region features, and the anchor of best IoU for proposals. */
export function LevelAssignment() {
  const t = useTokens()
  const { values: state, set } = useParams({ cx: 520, cy: 380, w: 120, h: 300 })
  const box: Box = [state.cx - state.w / 2, state.cy - state.h / 2, state.cx + state.w / 2, state.cy + state.h / 2]
  const r = useMemo(() => {
    const k = pyramidLevel(state.w, state.h)
    const stride = 2 ** k
    // Cell edges of level k over the box and one cell around it.
    const grid: Seg[] = []
    const [x0, y0, x1, y1] = box
    const gx0 = Math.max(0, Math.floor(x0 / stride - 1) * stride)
    const gx1 = Math.min(W, Math.ceil(x1 / stride + 1) * stride)
    const gy0 = Math.max(0, Math.floor(y0 / stride - 1) * stride)
    const gy1 = Math.min(H, Math.ceil(y1 / stride + 1) * stride)
    for (let gx = gx0; gx <= gx1; gx += stride) grid.push([gx, gy0, gx, gy1])
    for (let gy = gy0; gy <= gy1; gy += stride) grid.push([gx0, gy, gx1, gy])
    // The best anchor of each level at the box's centre cell.
    const best = LEVELS.map((lv) => {
      const as = anchorsAt(lv, state.cx, state.cy)
      const ious = toFlat(boxIou([box], as))
      const i = ious.indexOf(Math.max(...ious))
      return { level: lv, iou: ious[i], anchor: as[i] }
    })
    const top = best.reduce((a, b) => (b.iou > a.iou ? b : a))
    return { k, stride, grid: segmentCurve(grid), best, top }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state.cx, state.cy, state.w, state.h])

  const buildImage = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: `P${r.k} cells`, ...r.grid, colour: t.muted, width: 1 },
            { name: 'best anchor', ...segmentCurve(outline(r.top.anchor)), colour: t.tab1, dash: 'dashed', width: 1.5 },
            { name: 'object box', ...segmentCurve(outline(box)), colour: t.tab0, width: 2 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x (pixels)', limits: [0, W] },
          y: { label: 'y (pixels)', limits: [0, H], inverse: true },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [r, t, state.cx, state.cy, state.w, state.h],
  )
  const buildBars = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            LEVELS.map((k) => `P${k}`),
            [{ name: 'best anchor IoU', values: r.best.map((b) => b.iou), colour: t.tab1 }],
          ),
        ],
        {
          figure: fig,
          x: { label: 'pyramid level' },
          y: { label: 'IoU of best anchor at the centre cell', limits: [0, 1] },
        },
      ),
    [r, t],
  )
  const clampW = (v: number) => Math.min(W, Math.max(8, Math.round(v)))
  const clampH = (v: number) => Math.min(H, Math.max(8, Math.round(v)))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which pyramid level handles an object"
      caption="Left: an 800 × 1024 image with one object box. Drag the centre point to move the box and the corner point to resize it. The grid is the cell lattice of the level that FPN's equation assigns to the box for region features, k = ⌊4 + log₂(√(wh)/224)⌋ clamped to P2 to P5: an unclamped box spans 14 to 28 cells per side of its level. The dashed box is the anchor of best IoU at the box's centre cell. Right: that best IoU on each level, for anchors of side 32 on P2 doubling to 512 on P6, in three aspect ratios. An anchor spans 8 cells per side of its level, so proposals, which are matched to anchors by IoU, sit one or two levels above the level the equation gives the same box."
      readouts={[
        {
          label: 'box',
          value: `${Math.round(state.w)} × ${Math.round(state.h)}, √(wh) = ${formatNumber(Math.sqrt(state.w * state.h))}`,
        },
        { label: 'level by the equation', value: `P${r.k}, stride ${r.stride}` },
        {
          label: 'cells covered on that level',
          value: `${formatNumber(state.w / r.stride)} × ${formatNumber(state.h / r.stride)}`,
        },
        { label: 'level of the best anchor', value: `P${r.top.level}, IoU ${formatNumber(r.top.iou)}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={432 / PANEL}
          narrowAspect={720 / PANEL}
          build={buildImage}
          overlay={
            <>
              <DraggablePoints
                points={[[state.cx, state.cy]]}
                labels={['centre']}
                colour={t.fg}
                constrain={KEEP_CENTRE}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ cx: Math.round(p[0]), cy: Math.round(p[1]) })
                }}
              />
              <DraggablePoints
                points={[[box[2], box[3]]]}
                labels={['corner']}
                colour={t.fg}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ w: clampW(2 * (p[0] - state.cx)), h: clampH(2 * (p[1] - state.cy)) })
                }}
              />
            </>
          }
        />
        <ResponsiveChart className="min-w-0" aspect={288 / PANEL} narrowAspect={720 / PANEL} build={buildBars} />
      </div>
    </FigureFrame>
  )
}
