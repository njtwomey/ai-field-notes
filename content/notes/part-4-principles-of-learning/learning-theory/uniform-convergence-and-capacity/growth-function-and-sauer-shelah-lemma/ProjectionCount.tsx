import { useCallback, useMemo, useState } from 'react'
import { conceptClasses } from 'omai-engine/learn'
import { cartesian, lines, points as pointLayer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'

const START: [number, number][] = [
  [-0.6, -0.4],
  [0.7, -0.5],
  [0.1, 0.7],
  [0.6, 0.5],
  [-0.7, 0.4],
  [0, -0.9],
  [-0.2, 0.1],
  [0.9, 0.1],
]
const clamp = (v: number) => Math.max(-1.1, Math.min(1.1, v))

/** omai's concept class for each family; intervals read the first coordinate x₁ only. */
const CLASSES = {
  'half-planes': conceptClasses.halfspaces(2),
  rectangles: conceptClasses.boxes(2),
  intervals: conceptClasses.interval,
} as const
type Family = keyof typeof CLASSES

/**
 * Every labelling of the points (bit i of the index is point i positive), as ±1 labels, with whether the class realises
 * it (the class's own oracle: a feasibility linear program for half-planes, the bounding box of the positives for
 * rectangles and intervals).
 */
function shatteringTable(points: readonly (readonly number[])[], family: Family) {
  const cls = CLASSES[family]
  const input = cls.dimension === 1 ? points.map((p) => [p[0]]) : points
  const n = points.length
  const labellings: number[][] = []
  const realised: boolean[] = []
  for (let mask = 0; mask < 2 ** n; mask++) {
    const positive = Array.from({ length: n }, (_, i) => ((mask >> i) & 1) === 1)
    labellings.push(positive.map((p) => (p ? 1 : -1)))
    realised.push(cls.realises(input, positive))
  }
  const count = realised.filter(Boolean).length
  return { labellings, realised, count, shattered: count === 2 ** n }
}

/**
 * The number of labellings of the first k points that the class realises, for k = 1, …, n, read off the table of all n
 * points: a labelling of the first k points is realised exactly when some realised labelling of all n points restricts
 * to it (the hypothesis that realises it labels the other points somehow).
 */
function prefixCounts(table: ReturnType<typeof shatteringTable>, n: number): number[] {
  return Array.from({ length: n }, (_, i) => {
    const seen = new Set<number>()
    table.realised.forEach((ok, mask) => {
      if (ok) seen.add(mask % 2 ** (i + 1))
    })
    return seen.size
  })
}

const FAMILIES: { value: Family; label: string }[] = [
  { value: 'half-planes', label: 'half-planes (VC dimension 3)' },
  { value: 'rectangles', label: 'axis-aligned rectangles (VC 4)' },
  { value: 'intervals', label: 'intervals on x₁ (VC 2)' },
]
const IN_BOX = inBox([-1.1, 1.1], [-1.1, 1.1])

/**
 * The projection of a class on a point set the reader moves: every labelling of the first n points, whether the class
 * realises it, and the number realised on the first k points for k = 1, …, n beside 2^k.
 */
export function ProjectionCount() {
  const t = useTokens()
  const { values, set } = useParams({ count: 5, family: 'half-planes' as Family })
  const { count, family } = values
  const [moved, setMoved] = useState<[number, number][]>(START)
  const points = useMemo(() => moved.slice(0, count), [moved, count])
  const table = useMemo(() => shatteringTable(points, family), [points, family])
  const realised = useMemo(() => prefixCounts(table, points.length), [table, points.length])
  const walk = usePlayback(table.labellings.length, { fps: 60 })
  const at = Math.min(walk.frame, table.labellings.length - 1)
  const y = table.labellings[at]
  const sizes = useMemo(() => points.map((_, i) => i + 1), [points])
  const all = useMemo(() => sizes.map((size) => 2 ** size), [sizes])
  const of = (sign: number) => {
    const idx = points.flatMap((_, i) => (y[i] === sign ? [i] : []))
    return { x: idx.map((i) => points[i][0]), y: idx.map((i) => points[i][1]) }
  }
  const negative = of(-1)
  const positive = of(1)
  const shown = table.realised[at] ? 'realised' : 'not realised'

  // Rebuilt every render: the colours follow the playing labelling frame by frame.
  const buildSample = (fig: Figure) =>
    cartesian(
      [
        ...(negative.x.length > 0
          ? [pointLayer([{ name: 'negative', ...negative, colour: t.tab0, size: 22, opacity: 0.85 }])]
          : []),
        ...(positive.x.length > 0
          ? [pointLayer([{ name: 'positive', ...positive, colour: t.tab1, size: 22, opacity: 0.85 }])]
          : []),
      ],
      {
        figure: fig,
        title: `labelling ${at}: ${shown}`,
        aspect: 'equal',
        x: { label: 'x₁', limits: [-1.2, 1.2] },
        y: { label: 'x₂', limits: [-1.2, 1.2] },
      },
    )
  const buildCounts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'all labellings, 2ᵏ', x: sizes, y: all, colour: t.fg, width: 2, dash: 'dashed' },
            { name: 'realised by the class', x: sizes, y: realised, colour: t.tab2, width: 2, markers: true },
          ]),
        ],
        {
          figure: fig,
          title: 'labellings realised on the first k points',
          x: { label: 'first k points', limits: [0.5, 8.5] },
          y: { label: 'labellings', limits: [1, 300], scale: 'log' },
        },
      ),
    [sizes, all, realised, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The projection of a class on a sample"
      playback={walk}
      controls={
        <>
          <NumberField
            label="points n"
            value={count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={8}
            integer
            ladder={[3, 4, 5, 8]}
            slider={false}
          />
          <Select label="class" value={family} options={FAMILIES} onChange={(v) => set({ family: v })} />
          <div className="w-full">
            <Player controller={walk} stamp={(f) => `labelling ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'realised on n points', value: `${table.count} of ${table.labellings.length}` },
        { label: 'shattered', value: table.shattered ? 'yes' : 'no' },
        { label: 'labelling shown', value: shown },
      ]}
      caption="Left: the points, coloured by the labelling the player is on (positive in slot 1, negative in slot 0); drag any point. Right: the number of labellings the class realises on the first k points, beside all 2ᵏ. The engine's shatteringTable decides each labelling exactly (a feasibility linear program for half-planes, the bounding box of the positives for rectangles and intervals). The realised count follows 2ᵏ up to the VC dimension and then falls away. Making three points collinear removes labellings: the growth function is the count for the best-placed points."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildSample}
          overlay={
            <DraggablePoints
              points={points}
              constrain={IN_BOX}
              colour={t.fg}
              labels={points.map((_, i) => `${i + 1}`)}
              onChange={(pts) =>
                setMoved((m) => [
                  ...pts.map((p): [number, number] => [clamp(p[0]), clamp(p[1])]),
                  ...m.slice(pts.length),
                ])
              }
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildCounts} />
      </div>
    </FigureFrame>
  )
}
