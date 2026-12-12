import { useCallback, useMemo } from 'react'
import { boxIou } from 'omai-engine/metrics'
import { item, toFlat } from 'omai-engine/tensor'
import {
  BETWEEN_THRESHOLDS,
  decodeBoxes,
  encodeBoxes,
  generateAnchors,
  gridAnchors,
  matchAnchors,
  type BoxCoords as Box,
} from 'omai-engine/vision'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { anchorFreeTargets } from '../_shared/detection'
import { ReadoutGroups } from '../_shared/ReadoutGroups'

const SIDE = 256
const STRIDE = 16
const CELLS = SIDE / STRIDE
/** Nine anchors per cell: sides 32, 64, 128 by aspect ratios h/w = 1/2, 1, 2. */
const SIZES = [32, 64, 128]
const RATIOS = [0.5, 1, 2]
/** The cell's anchors (ratio-major, then size) centred on the cell, not on its corner as torchvision's grid puts them. */
const BASE = generateAnchors(SIZES, RATIOS).map((b) => b.map((v) => v + STRIDE / 2))
const GRID = {
  anchors: gridAnchors(BASE, [CELLS, CELLS], [STRIDE, STRIDE]),
  index: Array.from({ length: CELLS * CELLS * BASE.length }, (_, i) => {
    const cell = Math.floor(i / BASE.length)
    const a = i % BASE.length
    return {
      row: Math.floor(cell / CELLS),
      col: cell % CELLS,
      size: a % SIZES.length,
      ratio: Math.floor(a / SIZES.length),
    }
  }),
}
const POINTS = Array.from(
  { length: CELLS * CELLS },
  (_, i) => [((i % CELLS) + 0.5) * STRIDE, (Math.floor(i / CELLS) + 0.5) * STRIDE] as const,
)
const RULES = {
  retinanet: { positive: 0.5, negative: 0.4 },
  fasterrcnn: { positive: 0.7, negative: 0.3 },
} as const
type Rule = 'retinanet' | 'fasterrcnn' | 'fcos'
const RULE_OPTIONS: { value: Rule; label: string }[] = [
  { value: 'retinanet', label: 'anchors, IoU ≥ 0.5 positive, < 0.4 negative (RetinaNet)' },
  { value: 'fasterrcnn', label: 'anchors, IoU ≥ 0.7 positive, < 0.3 negative (RPN)' },
  { value: 'fcos', label: 'anchor-free: cells inside the box (FCOS)' },
]

/** Box outlines (and other segments) as one NaN-broken curve. */
type Seg = [number, number, number, number]
const outline = ([x0, y0, x1, y1]: Box): Seg[] => [
  [x0, y0, x1, y0],
  [x1, y0, x1, y1],
  [x1, y1, x0, y1],
  [x0, y1, x0, y0],
]
const segmentCurve = (segs: readonly Seg[]) => ({
  x: segs.flatMap(([x0, , x1]) => [x0, x1, Number.NaN]),
  y: segs.flatMap(([, y0, , y1]) => [y0, y1, Number.NaN]),
})
const CELL_EDGES = segmentCurve(
  Array.from({ length: CELLS + 1 }, (_, i): Seg[] => [
    [i * STRIDE, 0, i * STRIDE, SIDE],
    [0, i * STRIDE, SIDE, i * STRIDE],
  ]).flat(),
)
const f2 = (v: number) => formatNumber(Math.round(v * 1000) / 1000)
const OFFSET = { min: -1, max: 1, step: 0.05 }
const KEEP_CENTRE = inBox([0, SIDE], [0, SIDE])

/** Anchors on a stride-16 grid matched to a ground-truth box, the box's offset targets, and an anchor-free alternative. */
export function AnchorMatching() {
  const t = useTokens()
  const { values: state, set } = useParams({
    rule: 'retinanet' as Rule,
    tx: 0.1,
    ty: -0.2,
    tw: 0.3,
    th: 0,
    cx: 130,
    cy: 80,
    w: 80,
    h: 60,
  })
  const truth: Box = [state.cx - state.w / 2, state.cy - state.h / 2, state.cx + state.w / 2, state.cy + state.h / 2]
  const { tx, ty, tw, th } = state

  const r = useMemo(() => {
    if (state.rule === 'fcos') {
      const targets = anchorFreeTargets(POINTS, [truth], [0, Infinity])
      const pos = targets.map((g, i) => (g.positive ? i : -1)).filter((i) => i >= 0)
      const best = pos.reduce((a, i) => (a < 0 || targets[i].centreness > targets[a].centreness ? i : a), -1)
      return { kind: 'fcos' as const, targets, pos, best }
    }
    const { positive, negative } = RULES[state.rule]
    const m = matchAnchors([truth], GRID.anchors, { highThreshold: positive, lowThreshold: negative })
    // The box's best anchor (the first, on ties) is positive whatever its IoU, so no object goes unmatched.
    const iou = toFlat(boxIou([truth], GRID.anchors))
    const best = iou.reduce((b, v, i) => (v > iou[b] ? i : b), 0)
    const positives = m.map((g, i) => (g >= 0 || i === best ? i : -1)).filter((i) => i >= 0)
    const ignored = m.filter((g, i) => g === BETWEEN_THRESHOLDS && i !== best).length
    const anchor = GRID.anchors[best]
    const [target] = encodeBoxes([truth], [anchor])
    return { kind: 'anchors' as const, positives, ignored, best, bestIou: iou[best], anchor, target }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state.rule, state.cx, state.cy, state.w, state.h])

  const decoded = r.kind === 'anchors' ? decodeBoxes([[tx, ty, tw, th]], [r.anchor])[0] : null
  const clamp = (v: number) => Math.min(SIDE, Math.max(8, Math.round(v)))
  const bestCell = r.kind === 'anchors' ? GRID.index[r.best] : null
  const fcosBest = r.kind === 'fcos' && r.best >= 0 ? r.targets[r.best] : null

  const build = useCallback(
    (fig: Figure) => {
      const layers = [lines([{ name: 'cells', ...CELL_EDGES, colour: t.muted, width: 0.5 }])]
      if (r.kind === 'anchors') {
        layers.push(
          lines([
            ...(r.positives.length > 0
              ? [
                  {
                    name: 'positive anchors',
                    ...segmentCurve(r.positives.flatMap((i) => outline(GRID.anchors[i]))),
                    colour: t.tab0,
                    width: 1,
                  },
                ]
              : []),
            { name: 'best anchor', ...segmentCurve(outline(r.anchor)), colour: t.tab0, width: 2.5 },
            ...(decoded
              ? [
                  {
                    name: 'decoded prediction',
                    ...segmentCurve(outline(decoded)),
                    colour: t.tab1,
                    dash: 'dashed' as const,
                    width: 2,
                  },
                ]
              : []),
          ]),
        )
      } else {
        if (r.pos.length > 0)
          layers.push(
            points([
              {
                name: 'positive points',
                x: r.pos.map((i) => POINTS[i][0]),
                y: r.pos.map((i) => POINTS[i][1]),
                colour: t.tab0,
                size: 7,
              },
            ]),
          )
        if (fcosBest) {
          const [px, py] = POINTS[r.best]
          const [l, tp, rr, b] = fcosBest.ltrb
          layers.push(
            lines([
              {
                name: 'edge distances of the most central point',
                ...segmentCurve([
                  [px, py, px - l, py],
                  [px, py, px, py - tp],
                  [px, py, px + rr, py],
                  [px, py, px, py + b],
                ]),
                colour: t.tab1,
                width: 1.5,
              },
            ]),
          )
        }
      }
      layers.push(lines([{ name: 'ground-truth box', ...segmentCurve(outline(truth)), colour: t.fg, width: 2 }]))
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x (pixels)', limits: [0, SIDE] },
        y: { label: 'y (pixels)', limits: [0, SIDE], inverse: true },
      })
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [r, decoded, fcosBest, t, state.cx, state.cy, state.w, state.h],
  )

  const groups =
    r.kind === 'anchors'
      ? [
          {
            title: 'matching',
            items: [
              { label: 'positive anchors', value: String(r.positives.length) },
              { label: 'ignored anchors', value: String(r.ignored) },
              {
                label: 'best anchor',
                value: `cell (${bestCell!.row}, ${bestCell!.col}), side ${SIZES[bestCell!.size]}, h/w ${RATIOS[bestCell!.ratio]}, IoU ${f2(r.bestIou)}`,
              },
              { label: 'targets (t_x, t_y, t_w, t_h)', value: r.target.map((v) => f2(v)).join(', ') },
            ],
          },
          {
            title: 'decoding',
            items: [
              {
                label: 'decoded box (x₀, y₀, x₁, y₁)',
                value: decoded!.map((v) => formatNumber(Math.round(v * 10) / 10)).join(', '),
              },
              { label: 'IoU of decoded box with the truth', value: f2(item(boxIou([truth], [decoded!]))) },
            ],
          },
        ]
      : [
          {
            title: 'matching',
            items: [
              { label: 'positive points', value: String(r.pos.length) },
              {
                label: 'most central point: (l, t, r, b)',
                value: fcosBest ? fcosBest.ltrb.map((v) => formatNumber(Math.round(v * 10) / 10)).join(', ') : 'none',
              },
              { label: 'its centre-ness', value: fcosBest ? f2(fcosBest.centreness) : 'none' },
            ],
          },
        ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Anchors, matching and box offsets"
      controls={
        <div className="flex w-full flex-col gap-3">
          <Select label="assignment" value={state.rule} options={RULE_OPTIONS} onChange={(v) => set({ rule: v })} />
          {state.rule !== 'fcos' && (
            <ControlPanel title="predicted offsets for the best anchor" columns={4} collapsible={false}>
              <NumberField label="t_x" value={tx} onChange={(v) => set({ tx: v })} {...OFFSET} />
              <NumberField label="t_y" value={ty} onChange={(v) => set({ ty: v })} {...OFFSET} />
              <NumberField label="t_w" value={tw} onChange={(v) => set({ tw: v })} {...OFFSET} />
              <NumberField label="t_h" value={th} onChange={(v) => set({ th: v })} {...OFFSET} />
            </ControlPanel>
          )}
        </div>
      }
      caption="A 256 × 256 image under a stride-16 feature map (16 × 16 cells), with nine anchors per cell: sides 32, 64 and 128 in aspect ratios h/w of ½, 1 and 2. Drag the centre and the corner of the ground-truth box (ink). Under an anchor rule, every anchor with IoU at or above the positive threshold is a positive (coloured outlines); the anchor of highest IoU (heavy outline) is made positive even below it, so no object goes unmatched. The readouts give that anchor's regression targets; the offset sliders decode a prediction from it (dashed). Under the anchor-free rule, every cell centre inside the box is a positive point, with distances to the four edges as its target and centre-ness as its quality. Small boxes find few or no anchors above 0.7; the anchor-free rule gives any box a positive for every cell it contains."
    >
      <div className="flex flex-col gap-3">
        <div className="mx-auto w-full max-w-lg">
          <ResponsiveChart
            square
            build={build}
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
                  points={[[truth[2], truth[3]]]}
                  labels={['corner']}
                  colour={t.fg}
                  onChange={(pts) => {
                    const p = pts[0]
                    if (p) set({ w: clamp(2 * (p[0] - state.cx)), h: clamp(2 * (p[1] - state.cy)) })
                  }}
                />
              </>
            }
          />
        </div>
        <ReadoutGroups groups={groups} />
      </div>
    </FigureFrame>
  )
}
