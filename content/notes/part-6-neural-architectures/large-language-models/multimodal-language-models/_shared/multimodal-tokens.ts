/**
 * Token arithmetic of multimodal language models, for the figures of the multimodal-language-models chapter: visual
 * tokens of a patch grid under each kind of connector, audio token rates, interleaved sequences
 * with their loss and attention masks, and per-dimension binning of robot actions.
 */
import { kBinsDiscretizer } from 'omai-engine/learn/preprocessing'
import { Generator, keyFromPath } from 'omai-engine/random'
import { attentionMask as causalMask } from 'omai-engine/nn'
import { toArray, toFlat } from 'omai-engine/tensor'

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
 * The attention mask: row = query, column = key. Causal everywhere, or causal with full attention among the tokens of
 * the same image (Transfusion's bidirectional image blocks), from the engine's `attentionMask` with one bidirectional
 * span per image.
 */
export function attentionMask(seq: readonly Position[], bidirectionalImages: boolean): boolean[][] {
  const spans: [number, number][] = []
  if (bidirectionalImages)
    seq.forEach((p, t) => {
      if (p.modality !== 'image') return
      const last = spans[spans.length - 1]
      if (last && last[1] === t && seq[t - 1]?.segment === p.segment) last[1] = t + 1
      else spans.push([t, t + 1])
    })
  return (toArray(causalMask(seq.length, { bidirectional: spans })) as (boolean | number)[][]).map((row) =>
    row.map(Boolean),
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
 * Discretise one action dimension into `bins` equal-width bins between the chosen bounds, as action tokens, with the
 * engine's `kBinsDiscretizer` (uniform strategy, `range` at the quantiles, linear quantiles); values outside the bounds
 * fall in the edge bins. Returns the bounds, the bin width and a coder: a value's bin index and the bin centre it
 * decodes to.
 */
export function actionBins(
  sample: readonly number[],
  bins: number,
  bounds: Bounds,
  levels: [number, number] = [0.01, 0.99],
) {
  const fitted = kBinsDiscretizer({
    nBins: bins,
    strategy: 'uniform',
    quantileMethod: 'linear',
    ...(bounds === 'quantile' ? { range: { quantiles: levels } } : {}),
  }).fit({ x: sample.map((v) => [v]) })
  const edges = fitted.params.edges[0] ?? [0, 1]
  const lo = edges[0] ?? 0
  const hi = edges[edges.length - 1] ?? 1
  const encode = (xs: readonly number[]): number[] => toFlat(fitted.transform(xs.map((v) => [v])))
  const decode = (codes: readonly number[]): number[] => toFlat(fitted.inverseTransform(codes.map((c) => [c])))
  return { lo, hi, width: (hi - lo) / bins, encode, decode }
}
