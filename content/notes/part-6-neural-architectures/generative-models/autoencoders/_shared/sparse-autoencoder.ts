/**
 * The sparse-autoencoder study of the sparse-autoencoder note, composed from engine calls: 2-d points written as
 * sparse non-negative combinations of a few fixed unit directions (codes zero with a set probability, otherwise
 * uniform on [0.5, 1.5], plus Gaussian noise, drawn with omai-engine/random), an overcomplete sparse autoencoder
 * trained on them with omai-engine's `saeAlgorithm` (L1 penalty or top-k), and the match between the learned and
 * planted directions from `dictionaryRecovery`.
 */
import { dictionaryRecovery, saeAlgorithm, saeEncode, type SaeParams } from 'omai-engine/explain'
import { foldIn, keyFromPath, normal, uniform } from 'omai-engine/random'
import { tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

/** The planted directions, in degrees: four rays spread around the plane. */
export const RAY_ANGLES = [20, 80, 150, 250] as const

/** The planted directions as unit vectors, one per row. */
export const RAYS: number[][] = RAY_ANGLES.map((a) => [Math.cos((a * Math.PI) / 180), Math.sin((a * Math.PI) / 180)])

/** The input of {@link sparseAutoencoderRun}. */
export interface SparseAutoencoderInput {
  /** Points drawn. */
  readonly n: number
  /** Probability that a code is zero. */
  readonly sparsity: number
  /** Standard deviation of the added noise. */
  readonly noise: number
  /** Code units (dictionary size). */
  readonly latents: number
  readonly mode: 'l1' | 'topk'
  /** L1 weight (mode 'l1'). */
  readonly l1: number
  /** Active units kept (mode 'topk'). */
  readonly k: number
  readonly steps: number
  readonly learningRate: number
  readonly seed: number
}

/** A trained sparse autoencoder and its scores, as plain arrays. */
export interface SparseAutoencoderResult {
  readonly input: SparseAutoencoderInput
  /** The training points, n × 2. */
  readonly x: number[][]
  /** Encoder weights [2][latents], encoder bias [latents], decoder rows [latents][2] (unit length), decoder bias [2]. */
  readonly encoder: number[][]
  readonly encoderBias: number[]
  readonly decoder: number[][]
  readonly decoderBias: number[]
  /** Share of points on which each unit is active. */
  readonly firing: number[]
  /** Mean active units per point. */
  readonly l0: number
  /** Mean squared reconstruction error per point, and the mean squared norm of the points for scale. */
  readonly reconstruction: number
  readonly power: number
  /** Units active on no point. */
  readonly dead: number
  /** For each planted direction, the best |cosine| with a learned one and which one. */
  readonly similarity: number[]
  readonly match: number[]
}

/**
 * Draw points along the planted rays: x = Σ_j c_j d_j + noise, with c_j = 0 with probability `sparsity` and otherwise
 * uniform on [0.5, 1.5].
 *
 * @param n - Points.
 * @param sparsity - Probability that a code is zero.
 * @param noise - Standard deviation of the added Gaussian noise.
 * @param seed - Integer seed.
 * @returns The points and their codes.
 */
export function rayPoints(n: number, sparsity: number, noise: number, seed: number) {
  const root = keyFromPath(seed, 0)
  const m = RAYS.length
  const u = toFlat(uniform(foldIn(root, 0), [n, m]))
  const v = toFlat(uniform(foldIn(root, 1), [n, m]))
  const e = toFlat(normal(foldIn(root, 2), [n, 2]))
  const codes = Array.from({ length: n }, (_, i) =>
    Array.from({ length: m }, (_, j) => ((u[i * m + j] ?? 0) < sparsity ? 0 : 0.5 + (v[i * m + j] ?? 0))),
  )
  const x = codes.map((c, i) =>
    [0, 1].map((q) => c.reduce((s, cj, j) => s + cj * (RAYS[j]?.[q] ?? 0), noise * (e[i * 2 + q] ?? 0))),
  )
  return { x, codes }
}

/**
 * Train a sparse autoencoder on the ray points and score it.
 *
 * @param input - The data, the model and the training.
 * @param progress - Called with the fraction done.
 * @returns The trained parameters and scores.
 */
export function sparseAutoencoderRun(
  input: SparseAutoencoderInput,
  progress: (fraction: number) => void = () => {},
): SparseAutoencoderResult {
  const { x } = rayPoints(input.n, input.sparsity, input.noise, input.seed)
  const steps = Math.max(1, Math.round(input.steps))
  const k = Math.max(1, Math.round(input.k))
  const algorithm = saeAlgorithm(x, {
    features: Math.max(1, Math.round(input.latents)),
    sparsity: input.mode,
    l1Coefficient: input.l1,
    k,
    learningRate: input.learningRate,
    batchSize: 100,
    steps,
  })
  const run = runAlgorithm(algorithm, { key: keyFromPath(input.seed, 1), maxSteps: steps })
  progress(1)
  const state = run.state
  const params = state.params
  const decoder = toArray(params.decoder) as number[][]
  const codes = toArray(saeEncode(params, x, { sparsity: input.mode, k })) as number[][]
  const firing = decoder.map((_, j) => codes.reduce((s, row) => s + ((row[j] ?? 0) > 0 ? 1 : 0), 0) / codes.length)
  const recovery = dictionaryRecovery(RAYS, decoder)
  const power = x.reduce((s, r) => s + (r[0] ?? 0) ** 2 + (r[1] ?? 0) ** 2, 0) / x.length
  return {
    input,
    x,
    encoder: toArray(params.encoder) as number[][],
    encoderBias: Array.from(toFlat(params.encoderBias)),
    decoder,
    decoderBias: Array.from(toFlat(params.decoderBias)),
    firing,
    l0: state.l0,
    reconstruction: state.reconstruction,
    power,
    dead: state.dead,
    similarity: [...recovery.similarity],
    match: [...recovery.match],
  }
}

/**
 * The code and reconstruction of one point under a trained autoencoder (cheap: for a dragged point on the page).
 *
 * @param result - The trained autoencoder.
 * @param point - The input.
 * @returns The code (one value per unit) and the reconstruction.
 */
export function encodePoint(result: SparseAutoencoderResult, point: readonly [number, number]) {
  const params: SaeParams = {
    encoder: tensor(result.encoder) as Value,
    encoderBias: tensor(result.encoderBias) as Value,
    decoder: tensor(result.decoder) as Value,
    decoderBias: tensor(result.decoderBias) as Value,
  }
  const code = Array.from(
    toFlat(saeEncode(params, [[point[0], point[1]]], { sparsity: result.input.mode, k: Math.max(1, result.input.k) })),
  )
  const reconstruction = [0, 1].map((q) =>
    code.reduce((s, c, j) => s + c * (result.decoder[j]?.[q] ?? 0), result.decoderBias[q] ?? 0),
  )
  return { code, reconstruction }
}
