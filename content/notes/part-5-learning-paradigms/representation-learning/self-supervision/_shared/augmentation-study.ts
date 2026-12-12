/**
 * The augmentation study of the data-augmentation-for-self-supervision note: instance discrimination by two fixed
 * encoders that need no training, as a measure of the shortcuts a pretext task leaves open.
 *
 * Sources are images of two shapes (engine `shapes`) painted in a random foreground and background colour per image.
 * Two views of each source are made by a random crop and flip (engine `withRandomCrop`, `withRandomFlip`) and a colour
 * jitter with an optional random greyscale. Each view of the first set is matched to its nearest view of the second set
 * by a colour-histogram encoder and by a raw-pixel encoder; the share matched to their own partner is the accuracy of
 * the instance-discrimination task that the encoder solves without learning anything about shapes.
 *
 * The colour jitter is a stand-in for an engine `withColourJitter` (see OMAI_ENGINE_GAPS.md): SimCLR's recipe at
 * strength s, with brightness, contrast and saturation factors drawn from [1 - 0.8 s, 1 + 0.8 s] and a hue shift from
 * [-0.2 s, 0.2 s] of a full turn, built on the engine's `rgbToHsv` and `hsvToRgb`.
 */
import {
  asGenerated,
  generate,
  type Generated,
  type ImageData,
  images,
  withRandomCrop,
  withRandomFlip,
} from 'omai-engine/data'
import { shapes } from 'omai-engine/datasets'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage, toFlat } from 'omai-engine/tensor'
import { hsvToRgb, rgbToHsv } from 'omai-engine/vision'

/** Side of the source images in pixels. */
export const SOURCE_SIZE = 32
/** Colour-jitter strengths of the sweep. */
export const STRENGTHS = [0, 0.125, 0.25, 0.5, 0.75, 1]
/** Sources whose views are returned as examples. */
export const EXAMPLES = 4
const BINS = 4

export interface AugmentationInput {
  /** Side of the crop as a fraction of the image side, in (0, 1]. */
  readonly crop: number
  readonly flip: boolean
  /** Turn a fifth of the views grey. */
  readonly greyscale: boolean
  /** Number of sources, so the chance accuracy is 1 / batch. */
  readonly batch: number
  readonly seed: number
}

/** An RGB image as rows of [r, g, b] pixels, row 0 at the top. */
export type Rgb = number[][][]

export interface AugmentationResult {
  readonly input: AugmentationInput
  readonly strengths: number[]
  /** Accuracy of the colour-histogram encoder at each strength. */
  readonly colour: number[]
  /** Accuracy of the raw-pixel encoder at each strength. */
  readonly pixels: number[]
  /** The first EXAMPLES sources' two views at each strength: examples[strength][view][source]. */
  readonly examples: Rgb[][][]
}

/** Sources: two shapes per image, painted in a random foreground and background colour. */
function sources(batch: number, seed: number): { data: Float64Array; n: number } {
  const s = SOURCE_SIZE
  const { data } = generate(shapes, {
    knobs: { n: batch, size: s, perImage: 2, noise: 0.02 },
    key: keyFromPath(seed, 21),
  })
  const mask = toFlat(data.images)
  const colours = toFlat(new Generator(keyFromPath(seed, 22)).uniform([batch, 2, 3]))
  const out = new Float64Array(batch * s * s * 3)
  for (let i = 0; i < batch; i++)
    for (let p = 0; p < s * s; p++) {
      const m = mask[i * s * s + p] ?? 0
      for (let k = 0; k < 3; k++) {
        const fg = colours[i * 6 + k] ?? 0
        const bg = colours[i * 6 + 3 + k] ?? 0
        out[(i * s * s + p) * 3 + k] = bg * (1 - m) + fg * m
      }
    }
  return { data: out, n: batch }
}

/** Crop and flip every source once, with keys that do not depend on the jitter strength. */
function geometric(src: Float64Array, n: number, input: AugmentationInput, view: number): Generated<ImageData> {
  const side = Math.max(4, Math.min(SOURCE_SIZE, Math.round(input.crop * SOURCE_SIZE)))
  let g: Generated<ImageData> = asGenerated(images(fromStorage(src, [n, SOURCE_SIZE, SOURCE_SIZE, 3], 'float64')))
  g = withRandomCrop(g, { size: side, key: keyFromPath(input.seed, 23, view) })
  if (input.flip) g = withRandomFlip(g, { horizontal: 0.5, key: keyFromPath(input.seed, 24, view) })
  return g
}

const clip = (v: number) => Math.min(1, Math.max(0, v))

/** Colour jitter at a strength, with per-image uniform draws u in [-1, 1] shared across strengths. */
function jitter(
  pixels: ArrayLike<number>,
  n: number,
  side: number,
  strength: number,
  u: ArrayLike<number>,
  grey: ArrayLike<number>,
  greyscale: boolean,
): Rgb[] {
  const per = side * side * 3
  return Array.from({ length: n }, (_, i) => {
    const img = Array.from({ length: side }, (_, y) =>
      Array.from({ length: side }, (_, x) => [0, 1, 2].map((k) => pixels[i * per + (y * side + x) * 3 + k] ?? 0)),
    )
    const brightness = 1 + 0.8 * strength * (u[i * 4] ?? 0)
    const contrast = 1 + 0.8 * strength * (u[i * 4 + 1] ?? 0)
    const saturation = 1 + 0.8 * strength * (u[i * 4 + 2] ?? 0)
    const hue = 0.2 * strength * (u[i * 4 + 3] ?? 0) * 360
    let mean = 0
    for (const row of img) for (const p of row) mean += (0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]) / (side * side)
    const adjusted = img.map((row) =>
      row.map((p) => p.map((v) => clip((v * brightness - mean * brightness) * contrast + mean * brightness))),
    )
    const hsv = toFlat(rgbToHsv(adjusted))
    const shifted = Array.from({ length: side }, (_, y) =>
      Array.from({ length: side }, (_, x) => {
        const j = (y * side + x) * 3
        return [((hsv[j] ?? 0) + hue + 360) % 360, clip((hsv[j + 1] ?? 0) * saturation), hsv[j + 2] ?? 0]
      }),
    )
    const rgb = toFlat(hsvToRgb(shifted))
    const toGrey = greyscale && (grey[i] ?? 1) < 0.2
    return Array.from({ length: side }, (_, y) =>
      Array.from({ length: side }, (_, x) => {
        const j = (y * side + x) * 3
        const p = [rgb[j] ?? 0, rgb[j + 1] ?? 0, rgb[j + 2] ?? 0]
        if (!toGrey) return p
        const l = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
        return [l, l, l]
      }),
    )
  })
}

/** A coarse RGB histogram with BINS levels per channel, normalised to sum to 1. */
function colourHistogram(img: Rgb): number[] {
  const h = new Array<number>(BINS ** 3).fill(0)
  let total = 0
  for (const row of img)
    for (const p of row) {
      const b = p.map((v) => Math.min(BINS - 1, Math.floor(v * BINS)))
      h[(b[0] ?? 0) * BINS * BINS + (b[1] ?? 0) * BINS + (b[2] ?? 0)] += 1
      total++
    }
  return h.map((v) => v / total)
}

/** Grey pixels, centred and scaled to unit length. */
function pixelCode(img: Rgb): number[] {
  const g = img.flatMap((row) => row.map((p) => 0.299 * (p[0] ?? 0) + 0.587 * (p[1] ?? 0) + 0.114 * (p[2] ?? 0)))
  const m = g.reduce((a, b) => a + b, 0) / g.length
  const c = g.map((v) => v - m)
  const norm = Math.sqrt(c.reduce((a, b) => a + b * b, 0)) || 1
  return c.map((v) => v / norm)
}

/** Share of first views whose nearest second view (by the distance given) is their own partner. */
function matchRate(a: number[][], b: number[][], distance: (u: number[], v: number[]) => number): number {
  let hits = 0
  a.forEach((u, i) => {
    let best = 0
    let bestD = Number.POSITIVE_INFINITY
    b.forEach((v, j) => {
      const d = distance(u, v)
      if (d < bestD) {
        bestD = d
        best = j
      }
    })
    if (best === i) hits++
  })
  return hits / a.length
}

const l1 = (u: number[], v: number[]) => u.reduce((s, x, k) => s + Math.abs(x - (v[k] ?? 0)), 0)
const negDot = (u: number[], v: number[]) => -u.reduce((s, x, k) => s + x * (v[k] ?? 0), 0)

/** Instance-discrimination accuracy of the two encoders across colour-jitter strengths, with example views. */
export function augmentationStudy(input: AugmentationInput, progress?: (fraction: number) => void): AugmentationResult {
  const { data, n } = sources(input.batch, input.seed)
  const views = [0, 1].map((v) => geometric(data, n, input, v))
  const side = views[0]?.data.images.shape[1] ?? SOURCE_SIZE
  const draws = [0, 1].map((v) => toFlat(new Generator(keyFromPath(input.seed, 25, v)).uniform([n, 4], -1, 1)))
  const greys = [0, 1].map((v) => toFlat(new Generator(keyFromPath(input.seed, 26, v)).uniform([n])))
  const colour: number[] = []
  const pixels: number[] = []
  const examples: Rgb[][][] = []
  STRENGTHS.forEach((strength, si) => {
    const made = [0, 1].map((v) =>
      jitter(toFlat(views[v]?.data.images ?? []), n, side, strength, draws[v] ?? [], greys[v] ?? [], input.greyscale),
    )
    const [a, b] = [made[0] ?? [], made[1] ?? []]
    colour.push(matchRate(a.map(colourHistogram), b.map(colourHistogram), l1))
    pixels.push(matchRate(a.map(pixelCode), b.map(pixelCode), negDot))
    examples.push([a.slice(0, EXAMPLES), b.slice(0, EXAMPLES)])
    progress?.((si + 1) / STRENGTHS.length)
  })
  return { input, strengths: STRENGTHS, colour, pixels, examples }
}
