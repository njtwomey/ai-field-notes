import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { batchNorm, groupNorm } from 'omai-engine/nn'
import { fromStorage, item, mean, tensor, toFlat, variance as varianceOf, type Value } from 'omai-engine/tensor'
import { divergingRamp, gridEdges, rowAxis, rowY, SEQUENTIAL, topRowFirst, yRow } from '../_shared/grid-chart'

// The [N, C, H, W] = [2, 4, 2, 2] tensor of the note's worked example, channel by channel, pixels in row order.
const EXAMPLE = [
  [1, 3, 5, 7],
  [2, 2, 4, 4],
  [0, 4, 0, 4],
  [6, 6, 6, 10],
  [9, 11, 13, 15],
  [0, 0, 2, 2],
  [3, 3, 5, 5],
  [2, 4, 6, 8],
]
const N = 2
const C = 4
const EPS = 1e-5

type Method = 'batch' | 'layer' | 'instance' | 'group'
const LABELS: Record<Method, string> = {
  batch: 'batch norm: one channel, all examples',
  layer: 'layer norm: one example, all channels',
  instance: 'instance norm: one example, one channel',
  group: 'group norm, $G = 2$: one example, two channels',
}

/** Grid layout: column 2c + w, row 2n + h, so each example is a strip and each channel a 2 × 2 block. */
const index = (n: number, c: number, h: number, w: number) => ((n * C + c) * 2 + h) * 2 + w
const cell = (x: number, y: number) => ({ n: Math.floor(y / 2), h: y % 2, c: Math.floor(x / 2), w: x % 2 })

function shares(method: Method, a: { n: number; c: number }, b: { n: number; c: number }) {
  if (method === 'batch') return a.c === b.c
  if (method === 'layer') return a.n === b.n
  if (method === 'instance') return a.n === b.n && a.c === b.c
  return a.n === b.n && Math.floor(a.c / 2) === Math.floor(b.c / 2)
}

const XS = Array.from({ length: 2 * C }, (_, i) => i)
const YS = Array.from({ length: 2 * N }, (_, i) => i)

/** The tensor as the 2N × 2C grid of the figure, top row first. */
const grid = (flat: readonly number[]) =>
  YS.map((y) =>
    XS.map((x) => {
      const { n, c, h, w } = cell(x, y)
      return flat[index(n, c, h, w)] ?? 0
    }),
  )

const AXES = {
  x: {
    label: 'channel c (2 × 2 pixels each)',
    limits: [-0.5, 2 * C - 0.5] as [number, number],
    format: (v: number) => (Number.isInteger(v) && v % 2 === 0 ? `c = ${v / 2}` : ''),
  },
  y: rowAxis('example n (2 rows each)', 2 * N, (r) => (r % 2 === 0 ? `n = ${r / 2}` : '')),
  legend: false,
}

/**
 * The four normalisations of a convolutional activation tensor differ only in which values share a mean and a
 * variance. Pick a value; the values normalised together with it are marked.
 */
export function NormalisationAxes() {
  const t = useTokens()
  const { values: params, set } = useParams({ method: 'group' as Method, copy: false as boolean, x: 0, y: 0 })
  const method = params.method

  const values = useMemo(() => {
    const rows = params.copy ? [...EXAMPLE.slice(0, C), ...EXAMPLE.slice(0, C)] : EXAMPLE
    return rows.flat()
  }, [params.copy])

  const normalised = useMemo(() => {
    const x = fromStorage(Float64Array.from(values), [N, C, 2, 2], 'float64')
    const groups = { layer: 1, instance: C, group: 2 } as const
    const y: Value =
      method === 'batch'
        ? batchNorm(x, { training: true, eps: EPS }).output
        : groupNorm(x, groups[method], { eps: EPS })
    return toFlat(y)
  }, [values, method])

  const pick = cell(params.x, params.y)
  const members = useMemo(() => {
    const chosen = cell(params.x, params.y)
    const m = { x: [] as number[], y: [] as number[], v: [] as number[] }
    for (let y = 0; y < 2 * N; y++) {
      for (let x = 0; x < 2 * C; x++) {
        const at = cell(x, y)
        if (shares(method, chosen, at)) {
          m.x.push(x)
          m.y.push(rowY(y, 2 * N))
          m.v.push(values[index(at.n, at.c, at.h, at.w)] ?? 0)
        }
      }
    }
    return m
  }, [method, params.x, params.y, values])
  const mu = item(mean(tensor(members.v)))
  const variance = item(varianceOf(tensor(members.v)))
  const selected = index(pick.n, pick.c, pick.h, pick.w)

  const raw = useMemo(
    () =>
      heatmap(topRowFirst(grid(values)), {
        x: XS,
        y: YS,
        smooth: 'cells',
        ramp: SEQUENTIAL,
        range: [0, 15],
        label: 'x',
      }),
    [values],
  )
  const out = useMemo(
    () =>
      heatmap(topRowFirst(grid(normalised)), {
        x: XS,
        y: YS,
        smooth: 'cells',
        ramp: divergingRamp(t.mode),
        centre: 0,
        range: [-2.5, 2.5],
        label: 'normalised',
      }),
    [normalised, t.mode],
  )
  // Channel blocks and the line between the two examples, drawn over the opaque rasters.
  const edges = useMemo(
    () =>
      gridEdges(
        Array.from({ length: C + 1 }, (_, c) => 2 * c - 0.5),
        Array.from({ length: N + 1 }, (_, n) => 2 * n - 0.5),
        [-0.5, 2 * C - 0.5],
        [-0.5, 2 * N - 0.5],
      ),
    [],
  )
  const buildValues = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          raw,
          lines([{ ...edges, colour: t.fg, width: 1 }]),
          points([{ x: members.x, y: members.y, colour: t.fg, size: 10, name: 'normalised together' }]),
        ],
        { figure: fig, ...AXES },
      ),
    [raw, edges, t, members],
  )
  const buildNormalised = useCallback(
    (fig: Figure) => cartesian([out, lines([{ ...edges, colour: t.fg, width: 1 }])], { figure: fig, ...AXES }),
    [out, edges, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which values share a mean and a variance"
      caption="A [2, 4, 2, 2] activation tensor drawn as a grid: the two examples are the two strips, the four channels the 2 × 2 blocks across. Top: the values, with the set normalised together with the chosen value marked. Bottom: the tensor after normalisation, without scale or shift. Drag the marker to choose a value; switch the method to change the set. Batch normalisation's set runs across both examples, so replacing the second example changes the first example's output; the other three methods do not look at the other example."
      controls={
        <>
          <Select
            label="normalisation"
            value={method}
            options={(Object.keys(LABELS) as Method[]).map((value) => ({ value, label: LABELS[value] }))}
            onChange={(v) => set({ method: v })}
          />
          <Toggle
            label="second example replaced by a copy of the first"
            value={params.copy}
            onChange={(v) => set({ copy: v })}
          />
        </>
      }
      readouts={[
        { label: 'chosen value', value: `x[${pick.n}, ${pick.c}, ${pick.h}, ${pick.w}] = ${values[selected]}` },
        { label: 'values in its set', value: members.v.length },
        { label: 'set mean, variance', value: `${formatNumber(mu)}, ${formatNumber(variance)}` },
        { label: 'normalised value', value: formatNumber(normalised[selected] ?? 0) },
      ]}
    >
      <div className="space-y-3">
        <ResponsiveChart
          aspect={720 / 180}
          narrowAspect={350 / 180}
          build={buildValues}
          overlay={
            <DraggablePoints
              points={[[params.x, rowY(params.y, 2 * N)]]}
              labels={['value']}
              colour={t.tab0}
              constrain={chain(onGrid(1), inBox([0, 2 * C - 1], [0, 2 * N - 1]))}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ x: Math.round(p[0]), y: Math.round(yRow(p[1], 2 * N)) })
              }}
            />
          }
        />
        <ResponsiveChart aspect={720 / 180} narrowAspect={350 / 180} build={buildNormalised} />
      </div>
    </FigureFrame>
  )
}
