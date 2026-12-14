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
import { formatNumber } from 'omai-render/theme'
import type { BoxCoords } from 'omai-engine/vision'
import { matchSlots, type Slot, type Truth } from '../_shared/set-matching'

/** Image width and height, in the units of the boxes. */
const W = 12
const H = 8
const CLASSES = ['person', 'car']
/** Sizes (w, h) of the two true objects; their centres are dragged. */
const SIZES: [number, number][] = [
  [2, 4],
  [4, 2.5],
]
/** Six predicted slots, boxes as (cx, cy, w, h), probabilities of person, car and no object. */
const SLOTS: Slot[] = [
  { box: [3.2, 4.1, 2.2, 4.0], probs: [0.8, 0.05, 0.15] },
  { box: [2.7, 3.8, 1.8, 3.6], probs: [0.6, 0.05, 0.35] },
  { box: [8.3, 3.1, 4.2, 2.4], probs: [0.05, 0.7, 0.25] },
  { box: [9.0, 2.8, 3.4, 2.6], probs: [0.1, 0.55, 0.35] },
  { box: [6.0, 6.5, 2.0, 1.5], probs: [0.1, 0.1, 0.8] },
  { box: [10.5, 6.5, 1.5, 1.5], probs: [0.05, 0.1, 0.85] },
]
const KEEP = inBox([1, W - 1], [1, H - 1])

/** The outline of a (cx, cy, w, h) box as a closed polyline. */
function outline([cx, cy, w, h]: BoxCoords) {
  const [x0, x1, y0, y1] = [cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2]
  return { x: [x0, x1, x1, x0, x0], y: [y0, y0, y1, y1, y0] }
}

/** Outlines of several boxes in one series, separated by NaN. */
function outlines(boxes: BoxCoords[]) {
  const x: number[] = []
  const y: number[] = []
  for (const b of boxes) {
    const o = outline(b)
    x.push(...o.x, NaN)
    y.push(...o.y, NaN)
  }
  return { x, y }
}

/**
 * DETR's training-time matching: two true objects with draggable centres, six predicted slots, the matching cost of
 * every pair, and the one-to-one assignment of least total cost found by the Hungarian algorithm.
 */
export function SetMatching() {
  const t = useTokens()
  const { values, set } = useParams({ px: 3, py: 4, cx: 8.5, cy: 3, l1: 5, giou: 2 })
  const { px, py, cx, cy, l1, giou } = values
  const truths: Truth[] = useMemo(
    () => [
      { label: 0, box: [px, py, ...SIZES[0]] },
      { label: 1, box: [cx, cy, ...SIZES[1]] },
    ],
    [px, py, cx, cy],
  )
  const match = useMemo(() => matchSlots(truths, SLOTS, [W, H], { cls: 1, l1, giou }), [truths, l1, giou])
  const matched = useMemo(() => new Set(match.slotOf), [match])

  const build = useCallback(
    (fig: Figure) => {
      const centre = (b: BoxCoords) => [b[0], b[1]] as const
      const links = truths.map((tr, i) => {
        const s = SLOTS[match.slotOf[i]]
        return { x: [tr.box[0], s.box[0]], y: [tr.box[1], s.box[1]] }
      })
      const slotIdx = SLOTS.map((_, j) => j)
      return cartesian(
        [
          lines([
            {
              name: 'slot trained to "no object"',
              ...outlines(slotIdx.filter((j) => !matched.has(j)).map((j) => SLOTS[j].box)),
              colour: t.muted,
              width: 1,
              dash: 'dashed',
            },
            {
              name: 'matched slot',
              ...outlines(slotIdx.filter((j) => matched.has(j)).map((j) => SLOTS[j].box)),
              colour: t.tab0,
              width: 2,
            },
            { name: 'true object', ...outlines(truths.map((tr) => tr.box)), colour: t.fg, width: 2 },
            ...links.map((l, i) => ({
              name: `match ${i + 1}`,
              ...l,
              colour: t.tab0,
              width: 1,
              dash: 'dotted' as const,
            })),
          ]),
          points([
            {
              name: 'slot number',
              x: SLOTS.map((s) => s.box[0] - s.box[2] / 2),
              y: SLOTS.map((s) => s.box[1] + s.box[3] / 2),
              labels: SLOTS.map((_, j) => `${j + 1}`),
              labelPosition: 'right',
              labelColour: t.fgSecondary,
              symbol: 'none',
            },
            {
              name: 'object name',
              x: truths.map((tr) => centre(tr.box)[0]),
              y: truths.map((tr) => tr.box[1] - tr.box[3] / 2),
              labels: truths.map((tr) => CLASSES[tr.label]),
              labelPosition: 'bottom',
              labelColour: t.fg,
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: '$x$', limits: [0, W] },
          y: { label: '$y$', limits: [0, H] },
        },
      )
    },
    [truths, match, matched, t],
  )

  const row = (i: number) => {
    const j = match.slotOf[i]
    const c = match.costs[i][j]
    return `slot ${j + 1}: ${formatNumber(c.cls)} + ${l1} × ${formatNumber(c.l1)} + ${giou} × ${formatNumber(c.giou)} = ${formatNumber(c.total)}`
  }
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Matching predicted slots to objects"
      caption="Two true objects (ink) and six predicted slots, each a box with probabilities of person, car and no object. The cost of giving object $i$ to slot $j$ is minus the slot's probability of the object's class, plus the L1 distance between the boxes in fractions of the image size, minus their generalised IoU, the last two weighted as shown (DETR uses 5 and 2). The Hungarian algorithm picks the one-to-one assignment of least total cost (blue); the other four slots, the near-duplicates 2 and 4 included, are trained to predict no object. Drag the centre of either object: when the person moves onto slot 2's box, the match switches from slot 1 to slot 2."
      controls={
        <>
          <NumberField
            label="L1 weight"
            value={l1}
            onChange={(v) => set({ l1: v })}
            min={0}
            max={20}
            step={0.5}
            ladder={[0, 2, 5, 10]}
          />
          <NumberField
            label="generalised IoU weight"
            value={giou}
            onChange={(v) => set({ giou: v })}
            min={0}
            max={10}
            step={0.5}
            ladder={[0, 1, 2, 5]}
          />
        </>
      }
      readouts={[
        { label: 'person', value: row(0) },
        { label: 'car', value: row(1) },
        { label: 'total cost', value: formatNumber(match.total) },
      ]}
    >
      <ResponsiveChart
        aspect={W / H}
        label="True objects, predicted slots and their matching"
        build={build}
        overlay={
          <DraggablePoints
            points={[
              [px, py],
              [cx, cy],
            ]}
            labels={['person centre', 'car centre']}
            colour={t.tab1}
            constrain={KEEP}
            onChange={(pts) => {
              const [a, b] = pts
              if (a && (a[0] !== px || a[1] !== py)) set({ px: a[0], py: a[1] })
              if (b && (b[0] !== cx || b[1] !== cy)) set({ cx: b[0], cy: b[1] })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
