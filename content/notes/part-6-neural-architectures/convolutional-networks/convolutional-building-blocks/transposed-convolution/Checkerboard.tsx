import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { conv2d, convTranspose1d, convTranspose2d } from 'omai-engine/nn'
import { ones, pad, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { columnAxis, gridEdges, rowAxis, SEQUENTIAL, topRowFirst } from '../_shared/grid-chart'

/** Length of the 1-D input in the matrix panel, and side of the constant 2-D input in the overlap panel. */
const N1 = 4
const N2 = 8

type Method = 'transposed' | 'resize'

/**
 * A transposed convolution as a matrix, built column by column from one-hot inputs, and the 2-D output of a
 * transposed convolution (or of resize-then-convolve) on a constant input, which shows how many kernel taps land on
 * each output pixel.
 */
export function Checkerboard() {
  const t = useTokens()
  const { values, set } = useParams({ kernel: 3, stride: 2, method: 'transposed' as Method })
  const k = values.kernel
  const s = values.stride

  // Kernel taps 1, 2, …, k so each tap's place in the matrix can be read off.
  const matrix = useMemo(() => {
    const w = tensor([[Array.from({ length: k }, (_, u) => u + 1)]])
    const columns = Array.from({ length: N1 }, (_, i) => {
      const e = Array.from({ length: N1 }, (_, j) => (j === i ? 1 : 0))
      return toFlat(convTranspose1d(tensor([[e]]), w, { stride: s }))
    })
    const m = columns[0]?.length ?? 0
    return Array.from({ length: m }, (_, r) => columns.map((col) => col[r] ?? 0))
  }, [k, s])

  const overlap = useMemo(() => {
    const x = ones([1, 1, N2, N2])
    const w = ones([1, 1, k, k])
    let y: Value
    if (values.method === 'transposed') {
      y = convTranspose2d(x, w, { stride: s })
    } else {
      // Nearest-neighbour upsampling is itself a transposed convolution with an s × s kernel of ones and stride s.
      const up = convTranspose2d(x, ones([1, 1, s, s]), { stride: s })
      // 'Same' padding with the odd zero before: ⌈(k − 1)/2⌉ before and ⌊(k − 1)/2⌋ after on each axis.
      const p: [number, number] = [Math.ceil((k - 1) / 2), Math.floor((k - 1) / 2)]
      y = conv2d(pad(up, [[0, 0], [0, 0], p, p]), w)
    }
    // The [1, 1, H, W] output as H rows of W values.
    const H = y.shape[2] ?? 0
    const W = y.shape[3] ?? 0
    const flat = toFlat(y)
    return Array.from({ length: H }, (_, r) => flat.slice(r * W, (r + 1) * W))
  }, [k, s, values.method])

  const side = overlap.length
  // Interior: away from the borders by the kernel size, where every position has its full set of contributions.
  const interior = overlap.slice(k, side - k).flatMap((row) => row.slice(k, side - k))
  const lo = interior.length ? Math.min(...interior) : NaN
  const hi = interior.length ? Math.max(...interior) : NaN
  const m = matrix.length

  const cells = (n: number) => Array.from({ length: n }, (_, i) => i)
  const matrixLayer = useMemo(
    () =>
      heatmap(topRowFirst(matrix), {
        x: cells(N1),
        y: cells(matrix.length),
        smooth: 'cells',
        ramp: SEQUENTIAL,
        range: [0, 7],
        label: 'weight',
        colourBar: false,
      }),
    [matrix],
  )
  const overlapLayer = useMemo(
    () =>
      heatmap(topRowFirst(overlap), {
        x: cells(overlap.length),
        y: cells(overlap.length),
        smooth: 'cells',
        ramp: SEQUENTIAL,
        label: 'output',
      }),
    [overlap],
  )
  const gridLines = useMemo(
    () =>
      gridEdges(
        Array.from({ length: N1 + 1 }, (_, i) => i - 0.5),
        Array.from({ length: m + 1 }, (_, r) => r - 0.5),
        [-0.5, N1 - 0.5],
        [-0.5, m - 0.5],
      ),
    [m],
  )
  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian([matrixLayer, lines([{ ...gridLines, colour: t.muted, width: 1 }])], {
        figure: fig,
        x: columnAxis('input position i', N1),
        y: rowAxis('output position', m),
        legend: false,
      }),
    [matrixLayer, gridLines, t, m],
  )
  const buildOverlap = useCallback(
    (fig: Figure) =>
      cartesian([overlapLayer], {
        figure: fig,
        x: columnAxis('output column', side),
        y: rowAxis('output row', side),
        legend: false,
      }),
    [overlapLayer, side],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Transposed convolution: the matrix and the checkerboard"
      caption="Left: the matrix of a 1-D transposed convolution from 4 inputs, with kernel taps numbered 1 to $k$. Column $i$ is the kernel, placed $s$ rows further down than column $i - 1$; the transpose of this matrix is the strided convolution it inverts the shape of. Right: the output of upsampling a constant 8 × 8 image of ones with a $k \times k$ kernel of ones. With a transposed convolution, each output pixel's value is the number of kernel taps that land on it: when $k$ is not a multiple of $s$, neighbouring pixels receive different counts and a checkerboard appears. Resize-then-convolve gives every interior pixel the same count. Set $k = 4$, $s = 2$ for an even transposed upsampler, or $k = 3$, $s = 2$ for the checkerboard."
      controls={
        <>
          <NumberField label="kernel $k$" value={k} onChange={(v) => set({ kernel: v })} min={1} max={7} integer />
          <NumberField label="stride $s$" value={s} onChange={(v) => set({ stride: v })} min={1} max={4} integer />
          <Select
            label="upsampler (right panel)"
            value={values.method}
            options={[
              { value: 'transposed' as const, label: 'transposed convolution' },
              { value: 'resize' as const, label: 'nearest-neighbour resize, then convolve' },
            ]}
            onChange={(v) => set({ method: v })}
          />
        </>
      }
      readouts={[
        { label: '1-D output length $(n - 1)s + k$', value: `(${N1} − 1) · ${s} + ${k} = ${m}` },
        { label: '2-D output side', value: side },
        { label: 'interior values, min to max', value: `${formatNumber(lo)} to ${formatNumber(hi)}` },
        { label: 'uneven overlap', value: hi > lo ? `yes, ratio ${formatNumber(hi / lo)}` : 'no' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[2fr_3fr]">
        <ResponsiveChart className="min-w-0" aspect={270 / 320} narrowAspect={350 / 320} build={buildMatrix} />
        <ResponsiveChart className="min-w-0" aspect={420 / 320} narrowAspect={350 / 320} build={buildOverlap} />
      </div>
    </FigureFrame>
  )
}
