import { useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { abs, item, max, sub, tensor, toArray, type Value } from 'omai-engine/tensor'
import { conv2d, orientationPool, p4GroupConv, p4LiftingConv, p4Transform, rotate90 } from 'omai-engine/nn'

type Pattern = 'gamma' | 'arrow' | 'random'

/** The worked example's 5 × 5 image, and two 9 × 9 patterns with no rotational symmetry. */
const PATTERNS: Record<Exclude<Pattern, 'random'>, number[][]> = {
  gamma: [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0],
  ],
  arrow: [
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 0, 0, 0],
    [0, 0, 1, 0, 1, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 1, 1, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0],
  ],
}
const EDGE = [
  [1, 1, 1],
  [0, 0, 0],
  [-1, -1, -1],
]
const ORIENTATIONS = ['0°', '90°', '180°', '270°']

const image4 = (t: Value) => (toArray(t) as number[][][][])[0][0]
const maps5 = (t: Value) => (toArray(t) as number[][][][][])[0][0]
const err = (a: Value, b: Value) => item(max(abs(sub(a, b))))
const bound = (rows: number[][][]) => Math.max(1e-9, ...rows.flat(2).map(Math.abs))

const PATTERN_OPTIONS: { value: Pattern; label: string }[] = [
  { value: 'gamma', label: 'Γ, 5 × 5 (worked example)' },
  { value: 'arrow', label: 'bent arrow, 9 × 9' },
  { value: 'random', label: 'random, 9 × 9' },
]
type FilterName = 'edge' | 'random'
const FILTER_OPTIONS: { value: FilterName; label: string }[] = [
  { value: 'edge', label: 'edge detector (worked example)' },
  { value: 'random', label: 'random 3 × 3' },
]
const TURN_OPTIONS = ORIENTATIONS.map((label, value) => ({ value, label }))

/**
 * A p4 lifting layer and one group-convolution layer on a small image: rotating the input by a quarter turn rotates
 * every orientation map and moves it one orientation along.
 */
export function P4Equivariance() {
  const { values: state, set } = useParams({
    pattern: 'gamma' as Pattern,
    filter: 'edge' as FilterName,
    turns: 0,
    seed: 1,
  })
  const { pattern, filter, turns, seed } = state
  const t = useTokens()

  const r = useMemo(() => {
    const image =
      pattern === 'random'
        ? tensor([
            [
              (toArray(new Generator(keyFromPath(0, 'p4/image', seed)).normal([9, 9])) as number[][]).map((row) =>
                row.map((v) => (v > 0.6 ? 1 : 0)),
              ),
            ],
          ])
        : tensor([[PATTERNS[pattern]]])
    const w1 =
      filter === 'edge' ? tensor([[EDGE]]) : new Generator(keyFromPath(0, 'p4/lift', seed)).normal([1, 1, 3, 3])
    const w2 = new Generator(keyFromPath(0, 'p4/group', seed)).normal([1, 1, 4, 3, 3], 0, 0.5)
    const input = rotate90(image, turns)
    const lift = (v: Value) => p4LiftingConv(v, w1, { padding: 1 })
    const group = (v: Value) => p4GroupConv(lift(v), w2, { padding: 1 })
    const plain = (v: Value) => conv2d(v, w1, { padding: 1 })
    return {
      input: image4(input),
      lifted: maps5(lift(input)),
      grouped: maps5(group(input)),
      pooled: image4(orientationPool(group(input))),
      bounds: [bound(maps5(lift(image))), bound(maps5(group(image)))],
      liftError: err(lift(input), p4Transform(lift(image), turns)),
      groupError: err(group(input), p4Transform(group(image), turns)),
      plainError: err(plain(input), rotate90(plain(image), turns)),
    }
  }, [pattern, filter, turns, seed])

  const n = r.input.length
  const diverging = [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive]
  // One small image per panel: rows top first, so they are flipped for the heatmap (row 0 at the bottom).
  const panel = (title: string, z: number[][], range: [number, number], scale: 'diverging' | 'sequential') => {
    const image = heatmap([...z].reverse(), {
      x: [0, n - 1],
      y: [0, n - 1],
      smooth: 'cells',
      ramp: scale === 'diverging' ? diverging : palette.sequential,
      range,
      ...(scale === 'diverging' ? { centre: 0 } : {}),
      colourBar: false,
      cellText: (v, row, col) => `row ${n - 1 - row}, column ${col}: ${formatNumber(v)}`,
    })
    return (fig: Figure) =>
      cartesian(
        [
          image,
          points([
            { name: 'title', x: [(n - 1) / 2], y: [n - 0.3], symbol: 'none', labels: [title], labelColour: t.fg },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { show: false, splitLine: false, limits: [-0.5, n - 0.5] },
          y: { show: false, splitLine: false, limits: [-0.5, n + 0.6] },
        },
      )
  }
  const [b1, b2] = r.bounds
  const panels = [
    { key: 'input', build: panel('input', r.input, [0, 1], 'sequential') },
    ...r.lifted.map((z, k) => ({
      key: `lift-${k}`,
      build: panel(`lifted, ${ORIENTATIONS[k]}`, z, [-b1, b1], 'diverging'),
    })),
    { key: 'pooled', build: panel('max over orientations', r.pooled, [-b2, b2], 'diverging') },
    ...r.grouped.map((z, k) => ({
      key: `group-${k}`,
      build: panel(`group conv, ${ORIENTATIONS[k]}`, z, [-b2, b2], 'diverging'),
    })),
  ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rotating the input rotates and shifts the orientation maps"
      controls={
        <>
          <Select label="image" value={pattern} options={PATTERN_OPTIONS} onChange={(v) => set({ pattern: v })} />
          <Select label="lifting filter" value={filter} options={FILTER_OPTIONS} onChange={(v) => set({ filter: v })} />
          <Select
            label="rotate the input by"
            value={turns}
            options={TURN_OPTIONS}
            onChange={(v) => set({ turns: v })}
          />
          <NumberField
            label="seed (random image, filters)"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'lifting: max |L(rot x) − rot·L(x)|', value: formatNumber(r.liftError) },
        { label: 'group conv: max |G(rot x) − rot·G(x)|', value: formatNumber(r.groupError) },
        { label: 'plain conv: max |conv(rot x) − rot conv(x)|', value: formatNumber(r.plainError) },
      ]}
      caption="Top row: the input, rotated by the chosen angle, and the four orientation maps of a p4 lifting layer, which correlates the image with its filter turned by 0°, 90°, 180° and 270° (zero padding of 1 keeps the size). Bottom row: the maximum over orientations of one output channel of a p4 group-convolution layer applied to the lifted maps, with random filters on the group, then that channel's four orientation maps. Red is positive, blue negative, on a scale fixed for each row. Rotate the input by 90°: every map turns by 90° and moves one column to the right, the last column wrapping to the first. The orientation-pooled map only turns. A plain convolution with the same filter does not follow the rotation unless the filter has the image's rotational symmetry; the readouts give the three equivariance errors."
    >
      <div className="grid grid-cols-3 gap-2 md:grid-cols-5">
        {panels.map((p) => (
          <ResponsiveChart key={p.key} className="min-w-0" aspect={1} build={p.build} />
        ))}
      </div>
    </FigureFrame>
  )
}
