/**
 * Patch masking for the masked-image-modelling figure: one image of rendered shapes (engine `shapes` dataset), a
 * patch grid, a mask drawn by one of three strategies, and the masked pixels filled by harmonic interpolation from the
 * visible ones (engine `inpaint`). The interpolation error measures how much of the pretext task a model could solve
 * with no knowledge of the scene.
 *
 * The masks are the engine's `patchMask` (He et al., 2022): random sampling of patches without replacement, BEiT's
 * block-wise sampling of rectangles of patches, and grid-wise sampling that keeps a regular lattice of patches (one in
 * every 2 by 2 cell at a ratio of 0.75, multiples of 1/16 for other ratios); `maskToPixels` turns them into pixel masks.
 */
import { generate, maskToPixels, patchMask } from 'omai-engine/data'
import { shapes } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { image as raster } from 'omai-engine/signal'
import { tensor, toArray, toFlat } from 'omai-engine/tensor'
import { inpaint } from 'omai-engine/vision'

export type MaskStrategy = 'random' | 'block' | 'grid'

/** Side of the square image in pixels. */
export const IMAGE_SIZE = 32
/**
 * Jacobi sweeps of the harmonic interpolation. Holes start at the mean of the visible pixels, so a sweep count short of
 * convergence leaves the middle of the largest holes near that mean.
 */
const FILL_ITERATIONS = 600

/** n images of three shapes each, as [row][column] arrays with row 0 at the top. */
export function shapeImages(n: number, seed: number): number[][][] {
  const { data } = generate(shapes, {
    knobs: { n, size: IMAGE_SIZE, perImage: 3, noise: 0.02 },
    key: keyFromPath(seed, 11),
  })
  const flat = toFlat(data.images)
  const s = IMAGE_SIZE
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: s }, (_, y) => Array.from({ length: s }, (_, x) => flat[i * s * s + y * s + x] ?? 0)),
  )
}

/** A mask over a grid of patches, true where a patch is hidden, in row-major order (engine `patchMask`). */
export function hiddenPatches(grid: number, ratio: number, strategy: MaskStrategy, seed: number): boolean[] {
  return Array.from(toFlat(patchMask(keyFromPath(seed, 12), { grid, ratio, strategy })), Boolean)
}

/** The pixel mask of a patch mask: 1 where the pixel's patch is hidden (engine `maskToPixels`). */
export function pixelMask(hidden: readonly boolean[], grid: number, patch: number): number[][] {
  const rows = Array.from({ length: grid }, (_, r) => hidden.slice(r * grid, (r + 1) * grid))
  return toArray(maskToPixels(tensor(rows, { dtype: 'bool' }), patch)) as number[][]
}

/**
 * The mean Euclidean distance, in pixels, from a hidden pixel to the nearest visible one (SimMIM's AvgDist): the
 * distance over which a hidden pixel must be predicted.
 */
export function meanHiddenDistance(mask: readonly (readonly number[])[]): number {
  const d = toFlat(raster.distanceTransformEdt(mask as number[][]))
  const m = mask.flat()
  let total = 0
  let count = 0
  m.forEach((v, i) => {
    if (v) {
      total += d[i] ?? 0
      count++
    }
  })
  return count > 0 ? total / count : 0
}

/** What interpolation recovers of the hidden pixels. */
export interface FillResult {
  /** The image with hidden pixels filled by harmonic interpolation. */
  readonly filled: number[][]
  /** Root-mean-square error of the fill over the hidden pixels. */
  readonly rmse: number
  /** The same error for a fill with the mean of the visible pixels, which knows nothing about position. */
  readonly baseline: number
}

/** Fill the hidden pixels of an image from the visible ones and score the fill. */
export function fillHidden(image: readonly (readonly number[])[], mask: readonly (readonly number[])[]): FillResult {
  const filled = toArray(inpaint(image as number[][], mask as number[][], { maxIter: FILL_ITERATIONS })) as number[][]
  let visibleSum = 0
  let visible = 0
  for (let y = 0; y < image.length; y++)
    for (let x = 0; x < (image[y]?.length ?? 0); x++)
      if (!mask[y]?.[x]) {
        visibleSum += image[y]?.[x] ?? 0
        visible++
      }
  const mean = visible > 0 ? visibleSum / visible : 0
  let se = 0
  let seBase = 0
  let hidden = 0
  for (let y = 0; y < image.length; y++)
    for (let x = 0; x < (image[y]?.length ?? 0); x++)
      if (mask[y]?.[x]) {
        const v = image[y]?.[x] ?? 0
        se += ((filled[y]?.[x] ?? 0) - v) ** 2
        seBase += (mean - v) ** 2
        hidden++
      }
  return {
    filled,
    rmse: hidden > 0 ? Math.sqrt(se / hidden) : 0,
    baseline: hidden > 0 ? Math.sqrt(seBase / hidden) : 0,
  }
}

/** Inputs of the sweep: patch size and seed; the images and ratios are fixed. */
export interface SweepInput {
  readonly patch: number
  readonly seed: number
}

/** Mean relative interpolation error (fill RMSE over mean-fill RMSE) per strategy, at each mask ratio. */
export interface SweepResult {
  readonly input: SweepInput
  readonly ratios: number[]
  readonly error: Record<MaskStrategy, number[]>
}

export const SWEEP_RATIOS = [0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9]
const SWEEP_IMAGES = 8

/** Interpolation error against mask ratio for the three strategies, averaged over a few images. */
export function maskSweep(input: SweepInput, progress?: (fraction: number) => void): SweepResult {
  const grid = IMAGE_SIZE / input.patch
  const images = shapeImages(SWEEP_IMAGES, input.seed)
  const strategies: MaskStrategy[] = ['random', 'block', 'grid']
  const error = { random: [] as number[], block: [] as number[], grid: [] as number[] }
  let done = 0
  for (const strategy of strategies)
    for (const ratio of SWEEP_RATIOS) {
      let total = 0
      images.forEach((img, i) => {
        const mask = pixelMask(hiddenPatches(grid, ratio, strategy, input.seed * 100 + i), grid, input.patch)
        const r = fillHidden(img, mask)
        total += r.baseline > 0 ? r.rmse / r.baseline : 0
      })
      error[strategy].push(total / images.length)
      done++
      progress?.(done / (strategies.length * SWEEP_RATIOS.length))
    }
  return { input, ratios: SWEEP_RATIOS, error }
}
