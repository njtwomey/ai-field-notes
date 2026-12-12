/**
 * Token arithmetic of multimodal language models, for the figures of the multimodal-language-models chapter: visual
 * tokens of a patch grid under each kind of connector, any-resolution tiling, audio token rates, interleaved sequences
 * with their loss and attention masks, and per-dimension binning of robot actions.
 */
import { kBinsDiscretizer } from 'omai-engine/learn/preprocessing'
import { Generator, keyFromPath } from 'omai-engine/random'
import { quantile } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

/** How patch embeddings reach the language model. */
export type Connector = 'projector' | 'merge' | 'resampler'

/** The patch grid of a width × height image cut into patch × patch squares. */
export function patchGrid(width: number, height: number, patch: number) {
  const cols = Math.max(1, Math.floor(width / patch))
  const rows = Math.max(1, Math.floor(height / patch))
  return { cols, rows, patches: cols * rows }
}

/**
 * Visual tokens one image costs the language model. A projector passes every patch; merging maps each merge × merge
 * block of neighbouring patches to one token (pixel shuffle, Qwen2-VL's 2 × 2 merger); a resampler or Q-Former emits
 * its fixed number of query outputs whatever the image size.
 */
export function visualTokens(options: {
  width: number
  height: number
  patch: number
  connector: Connector
  queries?: number
  merge?: number
}) {
  const { cols, rows, patches } = patchGrid(options.width, options.height, options.patch)
  const m = Math.max(1, Math.round(options.merge ?? 2))
  const tokens =
    options.connector === 'projector'
      ? patches
      : options.connector === 'merge'
        ? Math.ceil(cols / m) * Math.ceil(rows / m)
        : Math.max(1, Math.round(options.queries ?? 64))
  return { cols, rows, patches, tokens }
}

/**
 * Any-resolution tiling as InternVL 1.5 does it; stands in for a missing engine function (`anyResolutionGrid` in
 * OMAI_ENGINE_GAPS.md). The grids of i × j tiles with at most `maxTiles` tiles are ordered by tile count; the grid
 * whose aspect ratio i / j is closest to the image's wins, and on a tie the larger grid wins when
 * the image has more than half its area. The image is resized to i·tile × j·tile and cut into i·j crops; a thumbnail
 * of the whole image, resized to one tile, is added when there is more than one crop.
 */
export function tileGrid(options: {
  width: number
  height: number
  tile: number
  maxTiles: number
  thumbnail: boolean
}) {
  const { width, height, tile } = options
  const max = Math.max(1, Math.round(options.maxTiles))
  const grids: [number, number][] = []
  for (let i = 1; i <= max; i++) for (let j = 1; i * j <= max; j++) grids.push([i, j])
  grids.sort((a, b) => a[0] * a[1] - b[0] * b[1] || a[0] - b[0])
  const aspect = width / height
  const area = width * height
  let best: [number, number] = [1, 1]
  let bestDiff = Number.POSITIVE_INFINITY
  for (const g of grids) {
    const diff = Math.abs(aspect - g[0] / g[1])
    if (diff < bestDiff) {
      bestDiff = diff
      best = g
    } else if (diff === bestDiff && area > 0.5 * tile * tile * g[0] * g[1]) best = g
  }
  const [cols, rows] = best
  const crops = cols * rows
  const withThumbnail = options.thumbnail && crops > 1
  return { cols, rows, crops, images: crops + (withThumbnail ? 1 : 0), resized: [cols * tile, rows * tile] as const }
}

/**
 * Tokens per second of audio on the two routes into a language model. Continuous route: a mel spectrogram with a hop
 * of `hopMs` milliseconds, an encoder that strides by `encoderStride` and a pooling layer that strides by
 * `poolStride`, each output frame one token through a projector. Discrete route: a codec at `codecRate` frames per
 * second with `levels` residual codebooks of `codebookSize` entries.
 */
export function audioTokenRates(options: {
  hopMs: number
  encoderStride: number
  poolStride: number
  codecRate: number
  levels: number
  codebookSize: number
}) {
  const mel = 1000 / options.hopMs
  const encoder = mel / Math.max(1, options.encoderStride)
  const pooled = encoder / Math.max(1, options.poolStride)
  const codecTokens = options.codecRate * options.levels
  const bitsPerSecond = codecTokens * Math.log2(options.codebookSize)
  return { mel, encoder, pooled, codecFrames: options.codecRate, codecTokens, bitsPerSecond }
}

/** One position of an interleaved sequence. */
export type Modality = 'text' | 'boi' | 'image' | 'eoi'
export interface Position {
  readonly modality: Modality
  /** Which segment of the document the position belongs to (0 for the first). */
  readonly segment: number
}

/** A document as text runs and images; an image of side g becomes g² tokens between begin- and end-of-image markers. */
export function interleave(segments: readonly ({ kind: 'text'; tokens: number } | { kind: 'image'; side: number })[]) {
  const out: Position[] = []
  segments.forEach((s, segment) => {
    if (s.kind === 'text') for (let i = 0; i < s.tokens; i++) out.push({ modality: 'text', segment })
    else {
      out.push({ modality: 'boi', segment })
      for (let i = 0; i < s.side * s.side; i++) out.push({ modality: 'image', segment })
      out.push({ modality: 'eoi', segment })
    }
  })
  return out
}

/** What the next-token loss is computed on. */
export type LossTask = 'all' | 'text' | 'image'

/**
 * Whether the target at each position enters the loss. Position t is the target predicted from positions before it.
 * `all`: every target (mixed-modal pretraining); `text`: the text after the last image only (image understanding,
 * the prompt and image as context); `image`: the image markers and image tokens only (image generation). The first
 * position has no context and is never a target.
 */
export function lossMask(seq: readonly Position[], task: LossTask): boolean[] {
  let lastImage = -1
  seq.forEach((p, t) => {
    if (p.modality === 'eoi') lastImage = t
  })
  return seq.map((p, t) => {
    if (t === 0) return false
    if (task === 'all') return true
    if (task === 'text') return p.modality === 'text' && t > lastImage
    return p.modality !== 'text'
  })
}

/**
 * The attention mask: row = query, column = key; stands in for a missing engine mask builder with bidirectional
 * spans. Causal everywhere, or causal with full attention among the tokens of the same image (Transfusion's
 * bidirectional image blocks).
 */
export function attentionMask(seq: readonly Position[], bidirectionalImages: boolean): boolean[][] {
  return seq.map((q, i) =>
    seq.map(
      (k, j) =>
        j <= i || (bidirectionalImages && q.modality === 'image' && k.modality === 'image' && q.segment === k.segment),
    ),
  )
}

/**
 * A seeded sample of one action dimension (an end-effector displacement in millimetres per step): mostly a normal
 * spread, with a small fraction of large outliers such as recovery motions.
 */
export function sampleActions(seed: number, n: number, outlierRate: number): number[] {
  const g = new Generator(keyFromPath(seed, 1))
  const z = toFlat(g.normal([n], 0, 4))
  const u = toFlat(g.uniform([n]))
  return z.map((v, i) => ((u[i] ?? 1) < outlierRate ? 6 * v : v))
}

/** Bounds of the bins: the sample's minimum and maximum (RT-2), or two of its quantiles (OpenVLA's 1st and 99th). */
export type Bounds = 'minmax' | 'quantile'

/**
 * Stands in for a `range` option of the engine's `kBinsDiscretizer` (OMAI_ENGINE_GAPS.md). Discretise one action
 * dimension into `bins` equal-width bins between the chosen bounds, as action tokens: values outside quantile bounds
 * are clipped to them. Built on the engine's `kBinsDiscretizer` (uniform strategy) fitted to the
 * clipped sample, and `quantile` for the bounds. Returns the bounds, the bin width and a coder: a value's bin index and
 * the bin centre it decodes to.
 */
export function actionBins(
  sample: readonly number[],
  bins: number,
  bounds: Bounds,
  levels: [number, number] = [0.01, 0.99],
) {
  const lo = bounds === 'quantile' ? quantile([...sample], levels[0]) : Math.min(...sample)
  const hi = bounds === 'quantile' ? quantile([...sample], levels[1]) : Math.max(...sample)
  const clip = (v: number) => Math.min(hi, Math.max(lo, v))
  const fitted = kBinsDiscretizer({ nBins: bins, strategy: 'uniform' }).fit({ x: sample.map((v) => [clip(v)]) })
  const encode = (xs: readonly number[]): number[] => toFlat(fitted.transform(xs.map((v) => [clip(v)])))
  const decode = (codes: readonly number[]): number[] => toFlat(fitted.inverseTransform(codes.map((c) => [c])))
  return { lo, hi, width: (hi - lo) / bins, encode, decode }
}
