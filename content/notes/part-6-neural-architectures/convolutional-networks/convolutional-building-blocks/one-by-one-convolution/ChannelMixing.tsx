import { useMemo } from 'react'
import { cartesian, heatmap, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { conv2d } from 'omai-engine/nn'
import { fromStorage, toFlat } from 'omai-engine/tensor'
import { columnAxis, divergingRamp, rowAxis, rowY, SEQUENTIAL, topRowFirst, yRow } from '../_shared/grid-chart'

const N = 8
const CHANNELS = ['red', 'green', 'blue'] as const

// An 8 × 8 RGB image: a red disc on a background that runs from green (left) to blue (right).
const IMAGE: number[][][] = (() => {
  const red: number[][] = []
  const green: number[][] = []
  const blue: number[][] = []
  for (let r = 0; r < N; r++) {
    const rr: number[] = []
    const gg: number[] = []
    const bb: number[] = []
    for (let c = 0; c < N; c++) {
      const disc = (r - 3.5) ** 2 + (c - 4) ** 2 < 6.5
      const t = c / (N - 1)
      rr.push(disc ? 0.9 : 0.1)
      gg.push(disc ? 0.15 : 0.8 * (1 - t) + 0.1)
      bb.push(disc ? 0.1 : 0.8 * t + 0.1)
    }
    red.push(rr)
    green.push(gg)
    blue.push(bb)
  }
  return [red, green, blue]
})()
const X = fromStorage(Float64Array.from(IMAGE.flat(2)), [1, 3, N, N], 'float64')
const cells = Array.from({ length: N }, (_, i) => i)
const grid = (flat: number[], channel: number) =>
  cells.map((r) => cells.map((c) => flat[channel * N * N + r * N + c] ?? 0))

/** The input panels, painted once. */
const INPUTS = IMAGE.map((z, c) =>
  heatmap(topRowFirst(z), {
    x: cells,
    y: cells,
    smooth: 'cells',
    ramp: SEQUENTIAL,
    range: [0, 1],
    label: CHANNELS[c],
    colourBar: c === 2,
  }),
)

const panel = (fig: Figure, layers: Layer[]) =>
  cartesian(layers, { figure: fig, x: columnAxis('column', N), y: rowAxis('row', N), legend: false })

const marker = (t: Tokens, i: number, j: number) => points([{ x: [j], y: [rowY(i, N)], colour: t.fg, size: 9 }])

/**
 * A 1 × 1 convolution with three input channels and two output channels: one 2 × 3 matrix applied to the colour vector
 * of every pixel. Drag the marked pixel to read its input vector and its two outputs.
 */
export function ChannelMixing() {
  const t = useTokens()
  const { values, set } = useParams({ r1: 0.3, g1: 0.59, b1: 0.11, r2: 1, g2: -1, b2: 0, col: 4, row: 3 })
  const W = [
    [values.r1, values.g1, values.b1],
    [values.r2, values.g2, values.b2],
  ]
  const key = W.flat().join(',')

  // The layer itself: kernels [C' = 2, C = 3, 1, 1].
  const output = useMemo(
    () => toFlat(conv2d(X, fromStorage(Float64Array.from(key.split(',').map(Number)), [2, 3, 1, 1], 'float64'))),
    [key],
  )
  const outputs = useMemo(
    () =>
      [0, 1].map((o) =>
        heatmap(topRowFirst(grid(output, o)), {
          x: cells,
          y: cells,
          smooth: 'cells',
          ramp: divergingRamp(t.mode),
          centre: 0,
          range: [-1.5, 1.5],
          label: `output ${o + 1}`,
        }),
      ),
    [output, t.mode],
  )

  const i = values.row
  const j = values.col
  const pixel = CHANNELS.map((_, c) => IMAGE[c]?.[i]?.[j] ?? 0)
  const y = [0, 1].map((o) => output[o * N * N + i * N + j] ?? 0)

  const buildInputs = useMemo(
    () => INPUTS.map((layer) => (fig: Figure) => panel(fig, [layer, marker(t, i, j)])),
    [t, i, j],
  )
  const buildOutputs = useMemo(
    () => outputs.map((layer) => (fig: Figure) => panel(fig, [layer, marker(t, i, j)])),
    [t, i, j, outputs],
  )
  const weight = (key: 'r1' | 'g1' | 'b1' | 'r2' | 'g2' | 'b2', label: string, step: number) => (
    <NumberField label={label} value={values[key]} onChange={(v) => set({ [key]: v })} min={-1} max={1} step={step} />
  )
  const handle = (
    <DraggablePoints
      points={[[j, rowY(i, N)]]}
      labels={['pixel']}
      colour={t.tab0}
      constrain={chain(onGrid(1), inBox([0, N - 1], [0, N - 1]))}
      onChange={(pts) => {
        const p = pts[0]
        if (p) set({ col: Math.round(p[0]), row: Math.round(yRow(p[1], N)) })
      }}
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A 1 × 1 convolution mixes channels at every pixel"
      caption="Top: the three input channels of an 8 × 8 colour image. Bottom: the two output channels of a 1 × 1 convolution, each a weighted sum of the three input values at the same pixel. The six weights form a 2 × 3 matrix, shared by all 64 pixels. Drag the marked pixel on the red channel to read its input vector and its outputs; move the weight sliders to change the matrix. The first output starts as the luminance weights (0.3, 0.59, 0.11), so it is the greyscale image; the second starts as red minus green, which lights up the disc."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="output channel 1 (initially luminance)" columns={3}>
            {weight('r1', 'weight on red', 0.01)}
            {weight('g1', 'weight on green', 0.01)}
            {weight('b1', 'weight on blue', 0.01)}
          </ControlPanel>
          <ControlPanel title="output channel 2 (initially red minus green)" columns={3}>
            {weight('r2', 'weight on red', 0.05)}
            {weight('g2', 'weight on green', 0.05)}
            {weight('b2', 'weight on blue', 0.05)}
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: `input at (${i}, ${j})`, value: `(${pixel.map((v) => formatNumber(v)).join(', ')})` },
        { label: 'output = W · input', value: `(${y.map((v) => formatNumber(v)).join(', ')})` },
        { label: 'weights', value: '2 × 3 = 6, whatever the image size' },
        { label: 'multiply-accumulates', value: `6 × ${N * N} pixels = ${6 * N * N}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        {buildInputs.map((build, c) => (
          <div key={CHANNELS[c]} className="min-w-0 space-y-1">
            <div className="text-center text-xs text-muted-foreground">input: {CHANNELS[c]}</div>
            <ResponsiveChart
              className="min-w-0"
              aspect={232 / 190}
              narrowAspect={350 / 190}
              build={build}
              overlay={c === 0 ? handle : undefined}
            />
          </div>
        ))}
      </div>
      <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
        {buildOutputs.map((build, o) => (
          <div key={o} className="min-w-0 space-y-1">
            <div className="text-center text-xs text-muted-foreground">output channel {o + 1}</div>
            <ResponsiveChart className="min-w-0" aspect={350 / 190} narrowAspect={350 / 190} build={build} />
          </div>
        ))}
      </div>
    </FigureFrame>
  )
}
