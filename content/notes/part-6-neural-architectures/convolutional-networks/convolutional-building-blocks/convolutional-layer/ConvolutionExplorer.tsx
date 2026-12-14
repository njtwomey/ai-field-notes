import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { conv2d } from 'omai-engine/nn'
import { fromStorage, toFlat } from 'omai-engine/tensor'
import { divergingRamp, SEQUENTIAL } from '../_shared/grid-chart'

const N = 12
const K = 3
/** The largest output size, at padding 1 and stride 1. */

// A 12 × 12 binary image: a hollow square and a filled bar. Rows are counted from the bottom, as on the chart.
const IMAGE: number[][] = Array.from({ length: N }, (_, r) =>
  Array.from({ length: N }, (_, c) => {
    const square = r >= 5 && r <= 10 && c >= 1 && c <= 6 && (r === 5 || r === 10 || c === 1 || c === 6)
    const bar = r >= 1 && r <= 3 && c >= 5 && c <= 10
    return square || bar ? 1 : 0
  }),
)

type KernelName = 'blur' | 'vertical' | 'horizontal' | 'sharpen'

// Row u of each kernel multiplies input row (top-left row + u), counted upwards like the image.
const KERNELS: Record<KernelName, number[][]> = {
  blur: [
    [1 / 9, 1 / 9, 1 / 9],
    [1 / 9, 1 / 9, 1 / 9],
    [1 / 9, 1 / 9, 1 / 9],
  ],
  vertical: [
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1],
  ],
  horizontal: [
    [-1, -1, -1],
    [0, 0, 0],
    [1, 1, 1],
  ],
  sharpen: [
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0],
  ],
}

const pixel = (r: number, c: number) => (r >= 0 && r < N && c >= 0 && c < N ? (IMAGE[r]?.[c] ?? 0) : 0)

const X = fromStorage(Float64Array.from(IMAGE.flat()), [1, 1, N, N], 'float64')

/** Cross-correlation with zero padding p and stride s: the convolution layer itself, as m rows of m values. */
function convolve(kernel: number[][], p: number, s: number): number[][] {
  const y = conv2d(X, fromStorage(Float64Array.from(kernel.flat()), [1, 1, K, K], 'float64'), { padding: p, stride: s })
  const m = y.shape[3] ?? 0
  const flat = toFlat(y)
  return Array.from({ length: y.shape[2] ?? 0 }, (_, i) => flat.slice(i * m, (i + 1) * m))
}

const range = (lo: number, hi: number) => Array.from({ length: hi - lo + 1 }, (_, i) => lo + i)

/**
 * A 3 × 3 kernel slides over a 12 × 12 image. The window on the input and the cell it produces on the output move
 * together; drag the window or set the output position with the sliders.
 */
export function ConvolutionExplorer() {
  const t = useTokens()
  const { values, set } = useParams({
    kernel: 'vertical' as KernelName,
    padding: '0' as '0' | '1',
    stride: '1' as '1' | '2',
    row: 4,
    col: 2,
  })
  const kernel = values.kernel
  const p = Number(values.padding)
  const s = Number(values.stride)
  const m = Math.floor((N + 2 * p - K) / s) + 1
  const i = Math.min(values.row, m - 1)
  const j = Math.min(values.col, m - 1)

  const output = useMemo(() => convolve(KERNELS[kernel], p, s), [kernel, p, s])
  const signed = kernel !== 'blur'
  const bound = kernel === 'sharpen' ? 5 : 3
  const inputLayer = useMemo(() => {
    const axis = range(-p, N - 1 + p)
    return heatmap(
      axis.map((r) => axis.map((c) => pixel(r, c))),
      { x: axis, y: axis, smooth: 'cells', ramp: SEQUENTIAL, range: [0, 1], label: 'pixel' },
    )
  }, [p])
  const outputLayer = useMemo(
    () =>
      heatmap(output, {
        x: range(0, output.length - 1),
        y: range(0, output.length - 1),
        smooth: 'cells',
        ...(signed
          ? { ramp: divergingRamp(t.mode), centre: 0, range: [-bound, bound] as [number, number] }
          : { ramp: SEQUENTIAL, range: [0, 1] as [number, number] }),
        label: 'output',
      }),
    [output, signed, bound, t.mode],
  )

  // Bottom-left corner of the window in input coordinates, and its outline half a cell outside the cell centres.
  const r0 = i * s - p
  const c0 = j * s - p
  const terms = KERNELS[kernel].flatMap((ku, u) => ku.map((kv, v) => kv * pixel(r0 + u, c0 + v)))

  const buildInput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          inputLayer,
          lines([
            {
              name: 'window',
              x: [c0 - 0.5, c0 + K - 0.5, c0 + K - 0.5, c0 - 0.5, c0 - 0.5],
              y: [r0 - 0.5, r0 - 0.5, r0 + K - 0.5, r0 + K - 0.5, r0 - 0.5],
              colour: t.fg,
              width: 2,
            },
          ]),
        ],
        { figure: fig, x: { label: 'column' }, y: { label: 'row' }, legend: false },
      ),
    [inputLayer, c0, r0, t],
  )
  const buildOutput = useCallback(
    (fig: Figure) =>
      cartesian([outputLayer, points([{ x: [j], y: [i], colour: t.fg, size: 9 }])], {
        figure: fig,
        x: { label: 'column j' },
        y: { label: 'row i' },
        legend: false,
      }),
    [outputLayer, i, j, t],
  )
  const clampOut = (v: number) => Math.min(Math.max(Math.round(v), 0), m - 1)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A 3 × 3 kernel sliding over an image"
      caption="Left: the input, with zero padding shown as the outer ring when padding is 1. Right: the output feature map. Drag the window on the input (or use the sliders) to choose an output cell; its value is the sum of the kernel times the nine pixels under the window. The same nine weights produce every output cell. Stride 2 skips every other position and roughly halves the output size."
      controls={
        <>
          <Select
            label="kernel"
            value={kernel}
            options={[
              { value: 'vertical' as const, label: 'vertical edge' },
              { value: 'horizontal' as const, label: 'horizontal edge' },
              { value: 'blur' as const, label: 'blur' },
              { value: 'sharpen' as const, label: 'sharpen' },
            ]}
            onChange={(v) => set({ kernel: v })}
          />
          <Choice
            label="padding $p$"
            value={values.padding}
            options={['0', '1'] as const}
            onChange={(v) => set({ padding: v })}
          />
          <Choice
            label="stride $s$"
            value={values.stride}
            options={['1', '2'] as const}
            onChange={(v) => set({ stride: v })}
          />
          <NumberField
            label="output row $i$"
            value={i}
            onChange={(v) => set({ row: v })}
            min={0}
            max={m - 1}
            step={1}
            integer
            slider
          />
          <NumberField
            label="output column $j$"
            value={j}
            onChange={(v) => set({ col: v })}
            min={0}
            max={m - 1}
            step={1}
            integer
            slider
          />
        </>
      }
      readouts={[
        { label: 'output size ⌊(n + 2p − k)/s⌋ + 1', value: `⌊(${N} + ${2 * p} − ${K})/${s}⌋ + 1 = ${m}` },
        { label: `y[${i}, ${j}]`, value: formatNumber(terms.reduce((a, b) => a + b, 0)) },
        { label: 'weights', value: `${K * K} (shared by all ${m * m} outputs)` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={350 / 320}
          narrowAspect={350 / 320}
          build={buildInput}
          overlay={
            <DraggablePoints
              points={[[c0 + 1, r0 + 1]]}
              labels={['window']}
              colour={t.tab0}
              onChange={(pts) => {
                const q = pts[0]
                if (q) set({ col: clampOut((q[0] - 1 + p) / s), row: clampOut((q[1] - 1 + p) / s) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={350 / 320} narrowAspect={350 / 320} build={buildOutput} />
      </div>
    </FigureFrame>
  )
}
