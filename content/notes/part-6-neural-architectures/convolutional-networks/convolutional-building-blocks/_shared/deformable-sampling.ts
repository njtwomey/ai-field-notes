/**
 * Deformable convolution at one output position, tap by tap, for the sampling-grid figure (Dai et al., 2017,
 * "Deformable Convolutional Networks", §2.1; Zhu et al., 2019, "Deformable ConvNets v2", §3.1). A k × k kernel reads
 * the regular grid p0 + p_n plus an offset Δp_n per tap, by bilinear interpolation with zeros outside the image:
 * y(p0) = Σ_n w_n x(p0 + p_n + Δp_n). The samples come from omai-engine's `mapCoordinates` (order 1, zero padding);
 * each tap's four integer neighbours, their bilinear weights and the gradient of the sample in its position (the
 * derivative of the bilinear patch the sample lies in, one-sided at integer positions) are what the figure draws.
 */
import { mapCoordinates } from 'omai-engine/signal/image'
import { tensor, toFlat } from 'omai-engine/tensor'

export type Vec2 = [number, number]

/** One integer neighbour of a sampled position, with its bilinear weight and pixel value. */
export type Neighbour = { row: number; col: number; weight: number; value: number }

export type DeformableTap = {
  /** Tap index n, row-major over the kernel. */
  index: number
  /** The regular position p0 + p_n, (row, column). */
  regular: Vec2
  /** The sampled position p0 + p_n + Δp_n. */
  position: Vec2
  /** The bilinear sample x there. */
  value: number
  /** The four integer neighbours of the position, top-left first. */
  neighbours: Neighbour[]
  /** The kernel weight w_n. */
  weight: number
}

/**
 * The output of a single-channel deformable convolution at `centre`, each tap, and the gradient of the output in each
 * tap's offset, w_n ∇x at the sample.
 */
export function deformableConvolutionAt(
  image: readonly number[],
  height: number,
  width: number,
  kernel: readonly number[],
  k: number,
  centre: Vec2,
  offsets: readonly Vec2[],
): { value: number; taps: DeformableTap[]; offsetGradient: Vec2[] } {
  const half = (k - 1) / 2
  const regular: Vec2[] = Array.from({ length: k * k }, (_, n) => [
    centre[0] + Math.floor(n / k) - half,
    centre[1] + (n % k) - half,
  ])
  const positions = regular.map((p, n): Vec2 => [p[0] + (offsets[n]?.[0] ?? 0), p[1] + (offsets[n]?.[1] ?? 0)])
  const img = tensor(Array.from({ length: height }, (_, r) => image.slice(r * width, (r + 1) * width)))
  const samples = toFlat(
    mapCoordinates(img, [positions.map((p) => p[0]), positions.map((p) => p[1])], { order: 1, mode: 'grid-constant' }),
  )
  const at = (r: number, c: number) => (r >= 0 && r < height && c >= 0 && c < width ? (image[r * width + c] ?? 0) : 0)
  const gradient: Vec2[] = []
  const taps = positions.map((position, n): DeformableTap => {
    const r0 = Math.floor(position[0])
    const c0 = Math.floor(position[1])
    const f = position[0] - r0
    const g = position[1] - c0
    const [x00, x01, x10, x11] = [at(r0, c0), at(r0, c0 + 1), at(r0 + 1, c0), at(r0 + 1, c0 + 1)]
    const weight = kernel[n] ?? 0
    gradient.push([
      weight * ((1 - g) * (x10 - x00) + g * (x11 - x01)),
      weight * ((1 - f) * (x01 - x00) + f * (x11 - x10)),
    ])
    return {
      index: n,
      regular: regular[n] ?? [0, 0],
      position,
      value: samples[n] ?? 0,
      neighbours: [
        { row: r0, col: c0, weight: (1 - f) * (1 - g), value: x00 },
        { row: r0, col: c0 + 1, weight: (1 - f) * g, value: x01 },
        { row: r0 + 1, col: c0, weight: f * (1 - g), value: x10 },
        { row: r0 + 1, col: c0 + 1, weight: f * g, value: x11 },
      ],
      weight,
    }
  })
  return { value: taps.reduce((a, t) => a + t.weight * t.value, 0), taps, offsetGradient: gradient }
}
