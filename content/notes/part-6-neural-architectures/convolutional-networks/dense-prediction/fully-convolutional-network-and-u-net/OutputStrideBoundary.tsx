import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { boundaryF1, maskIou } from 'omai-engine/metrics'
import { avgPool } from 'omai-engine/nn'
import { convTranspose } from 'omai-engine/numerics/convolution'
import { fromStorage, toFlat, type Tensor } from 'omai-engine/tensor'
import { cartesian, contours, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Choice, FigureFrame, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

/** Image side in pixels: divisible by every stride offered. */
const N = 128
const AXIS = Array.from({ length: N }, (_, i) => i)

/** The true mask: a disc, a 4-pixel-wide pole and a 12-pixel square. */
const MASK = (() => {
  const m = new Float64Array(N * N)
  for (let r = 0; r < N; r++)
    for (let c = 0; c < N; c++) {
      const disc = (r - 64) ** 2 + (c - 44) ** 2 <= 28 ** 2
      const pole = c >= 94 && c < 98 && r >= 16 && r < 112
      const square = r >= 20 && r < 32 && c >= 104 && c < 116
      m[r * N + c] = disc || pole || square ? 1 : 0
    }
  return m
})()

/**
 * The chart's y is N − 1 − row, so image row 0 sits at the top on a plain (not inverted) axis, and the tick labels give
 * the row back.
 */
const flipY = (row: number) => N - 1 - row
const ROW_LABEL = (v: number) => formatNumber(N - 1 - v)

/** Segments `[from, to]` in (column, row) as one NaN-broken curve in chart coordinates. */
const segmentCurve = (segs: readonly (readonly [number, number, number, number])[]) => ({
  x: segs.flatMap(([c0, , c1]) => [c0, c1, Number.NaN]),
  y: segs.flatMap(([, r0, , r1]) => [flipY(r0), flipY(r1), Number.NaN]),
})

/** Pixel edges where the true mask changes, drawn as the true outline. */
const OUTLINE = (() => {
  const segs: [number, number, number, number][] = []
  for (let r = 0; r < N; r++)
    for (let c = 0; c < N; c++) {
      const v = MASK[r * N + c]
      if (c + 1 < N && MASK[r * N + c + 1] !== v) segs.push([c + 0.5, r - 0.5, c + 0.5, r + 0.5])
      if (r + 1 < N && MASK[(r + 1) * N + c] !== v) segs.push([c - 0.5, r + 0.5, c + 0.5, r + 0.5])
    }
  return segmentCurve(segs)
})()

const ROWS = (flat: ArrayLike<number>) =>
  Array.from({ length: N }, (_, r) => Array.from(flat).slice(r * N, (r + 1) * N))

/**
 * The upsampling kernel of a stride-s transposed convolution: bilinear (FCN's initialisation, size 2s, a tent centred
 * between the middle taps) or nearest (an s × s block of ones).
 */
function upsamplingKernel(s: number, mode: 'bilinear' | 'nearest'): Tensor {
  const k = mode === 'bilinear' ? 2 * s : s
  const centre = (k - 1) / 2
  const w1 = Array.from({ length: k }, (_, i) => (mode === 'bilinear' ? 1 - Math.abs(i - centre) / s : 1))
  const w = new Float64Array(k * k)
  for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) w[i * k + j] = w1[i] * w1[j]
  return fromStorage(w, [1, 1, k, k], 'float64')
}

/**
 * The best a stride-s score map can do: each coarse cell holds the true fraction of foreground in it (average pooling
 * of the mask), and a transposed convolution brings the map back to full resolution.
 */
function scoreAtStride(s: number, mode: 'bilinear' | 'nearest'): number[] {
  if (s === 1) return Array.from(MASK)
  const coarse = avgPool(fromStorage(MASK, [1, 1, N, N], 'float64'), s)
  const pad = mode === 'bilinear' ? s / 2 : 0
  return toFlat(convTranspose(coarse, upsamplingKernel(s, mode), { stride: s, padding: pad }))
}

type Stride = 1 | 2 | 4 | 8 | 16 | 32
type Upsampling = 'bilinear' | 'nearest'
const STRIDES: { value: Stride; label: string }[] = [1, 2, 4, 8, 16, 32].map((s) => ({
  value: s as Stride,
  label: String(s),
}))
const UPSAMPLINGS: { value: Upsampling; label: string }[] = [
  { value: 'bilinear', label: 'bilinear' },
  { value: 'nearest', label: 'nearest' },
]

/** A perfect classifier read out at output stride s: how much of the mask survives the coarse map. */
export function OutputStrideBoundary() {
  const t = useTokens()
  const { values: state, set } = useParams({ stride: 8 as Stride, upsampling: 'bilinear' as Upsampling })
  const r = useMemo(() => {
    const score = scoreAtStride(state.stride, state.upsampling)
    const pred = score.map((v) => (v >= 0.5 ? 1 : 0))
    const grid: [number, number, number, number][] = []
    if (state.stride >= 4)
      for (let e = state.stride; e < N; e += state.stride) {
        grid.push([e - 0.5, -0.5, e - 0.5, N - 0.5])
        grid.push([-0.5, e - 0.5, N - 0.5, e - 0.5])
      }
    const poleRow = 64 * N
    const poleKept = pred.slice(poleRow + 94, poleRow + 98).some((v) => v === 1)
    // Rows bottom to top for the heatmap and contours (row i of the chart is image row N − 1 − i).
    const z = ROWS(score).reverse()
    return {
      z,
      grid: segmentCurve(grid),
      iou: maskIou(pred, MASK).estimate.value,
      f1: boundaryF1(ROWS(pred), ROWS(MASK)).estimate.value,
      poleKept,
    }
  }, [state.stride, state.upsampling])

  const surface = useMemo(
    () =>
      heatmap(r.z, {
        x: AXIS,
        y: AXIS,
        smooth: 'cells',
        ramp: palette.sequential,
        range: [0, 1],
        label: 'foreground score',
        opacity: 0.75,
      }),
    [r.z],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          contours(r.z, { x: AXIS, y: AXIS, levels: [0.5], colour: t.fg, labels: false, width: 1 }),
          ...(state.stride >= 4 ? [lines([{ name: 'coarse cells', ...r.grid, colour: t.muted, width: 1 }])] : []),
          lines([{ name: 'true outline', ...OUTLINE, colour: t.fg, width: 1.5 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'column', limits: [-0.5, N - 0.5] },
          y: { label: 'row', limits: [-0.5, N - 0.5], format: ROW_LABEL },
        },
      ),
    [r, surface, state.stride, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What a coarse score map can place"
      controls={
        <>
          <Choice label="output stride" value={state.stride} options={STRIDES} onChange={(v) => set({ stride: v })} />
          <Choice
            label="upsampling"
            value={state.upsampling}
            options={UPSAMPLINGS}
            onChange={(v) => set({ upsampling: v })}
          />
        </>
      }
      caption={`A 128 × 128 mask (outlined in ink): a disc, a pole 4 pixels wide and a 12-pixel square. Each cell of a stride-s score map is given the true share of foreground in its s × s block, the best any classifier at that stride can do; the map is then upsampled to full resolution by a transposed convolution and thresholded at 0.5 (the contour). Choose the output stride and the upsampling. At stride 4 every shape survives. At stride 8 the pole, which straddles two cells at a quarter each, disappears; at 16 the square goes too; at 32, the stride of FCN-32s, the disc is a blob. Nearest upsampling gives blocky outlines and a lower IoU than bilinear at every stride. Thin and small structures are lost before large boundaries are, which is why decoders bring back fine encoder maps.`}
      readouts={[
        { label: 'score map', value: `${N / state.stride} × ${N / state.stride} cells` },
        { label: 'mask IoU', value: formatNumber(r.iou) },
        { label: 'boundary F1 (2-pixel tolerance)', value: formatNumber(r.f1) },
        { label: 'pole found', value: r.poleKept ? 'yes' : 'no' },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
