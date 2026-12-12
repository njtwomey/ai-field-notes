/**
 * A sparse autoencoder recovering planted features, for the figure of sparse-autoencoders-for-interpretability, composed
 * from engine calls: vectors in `dim` dimensions written as sparse non-negative combinations of more unit directions
 * than dimensions (omai-engine's `sparseDictionary`), a sparse autoencoder trained on them with `saeAlgorithm` (L1 penalty or top-k),
 * and the match between learned and planted directions from `dictionaryRecovery`.
 */
import { generate } from 'omai-engine/data'
import { sparseDictionary } from 'omai-engine/datasets'
import { dictionaryRecovery, saeAlgorithm, saeEncode, type SaeParams } from 'omai-engine/explain'
import { keyFromPath, normal } from 'omai-engine/random'
import { toArray, type Value } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

/** The input of {@link saeRun}. */
export interface SaeInput {
  /** Planted directions and the chance that each one is off in a vector. */
  readonly features: number
  readonly dim: number
  readonly sparsity: number
  readonly noise: number
  /** Dictionary size of the autoencoder. */
  readonly latents: number
  readonly mode: 'l1' | 'topk'
  readonly l1: number
  readonly k: number
  readonly steps: number
  readonly learningRate: number
  readonly seed: number
}

/** A trained autoencoder against the plant. */
export interface SaeResult {
  readonly input: SaeInput
  /** Planted directions, one per row. */
  readonly truth: number[][]
  /** Learned decoder directions, one per row (unit length). */
  readonly dictionary: number[][]
  /** How often each latent fires on the data (0 for a dead latent). */
  readonly firing: number[]
  /** |cosine| between every planted direction (rows) and every learned one (columns). */
  readonly cosines: number[][]
  /** The mean best |cosine| of a random dictionary of the same size, for scale. */
  readonly chance: number
  /** For each planted direction, the best |cosine| with a learned one, and which one. */
  readonly similarity: number[]
  readonly match: number[]
  readonly meanSimilarity: number
  readonly dead: number
  /** Mean number of active latents per vector. */
  readonly l0: number
  /** Mean squared reconstruction error per vector, and the variance of the data for scale. */
  readonly reconstruction: number
  readonly variance: number
  /** The largest |cosine| between two planted directions. */
  readonly coherence: number
}

const ROWS = 512

/** Train the autoencoder and score it (about 0.2 s at 600 steps). */
export function saeRun(input: SaeInput, progress: (fraction: number) => void = () => {}): SaeResult {
  const data = generate(sparseDictionary, {
    key: keyFromPath(input.seed, 0),
    knobs: { n: ROWS, features: input.features, dim: input.dim, sparsity: input.sparsity, noise: input.noise },
  })
  const x = toArray(data.data.x) as number[][]
  const truth = (data.truth.extra?.['dictionary'] as number[][] | undefined) ?? []
  const steps = Math.max(1, Math.round(input.steps))
  const algorithm = saeAlgorithm(x, {
    features: Math.max(1, Math.round(input.latents)),
    sparsity: input.mode,
    l1Coefficient: input.l1,
    k: Math.max(1, Math.round(input.k)),
    learningRate: input.learningRate,
    batchSize: 128,
    steps,
  })
  const run = runAlgorithm(algorithm, { key: keyFromPath(input.seed, 3), maxSteps: steps })
  progress(1)
  const state = run.state
  const dictionary = toArray(state.params.decoder as Value) as number[][]
  const codes = toArray(
    saeEncode(state.params as SaeParams, x, { sparsity: input.mode, k: Math.max(1, Math.round(input.k)) }),
  ) as number[][]
  const firing = dictionary.map((_, j) => codes.reduce((s, row) => s + ((row[j] ?? 0) > 0 ? 1 : 0), 0) / codes.length)
  const recovery = dictionaryRecovery(truth, dictionary)
  const dim = input.dim
  const mean = Array.from({ length: dim }, (_, q) => x.reduce((s, r) => s + (r[q] ?? 0), 0) / x.length)
  const variance = x.reduce((s, r) => s + r.reduce((a, v, q) => a + (v - (mean[q] ?? 0)) ** 2, 0), 0) / x.length
  const unit = (v: number[]) => {
    const n = Math.hypot(...v) || 1
    return v.map((a) => a / n)
  }
  const cosines = truth.map((t) => dictionary.map((d) => Math.abs(unit(d).reduce((s, v, q) => s + v * (t[q] ?? 0), 0))))
  const random = toArray(normal(keyFromPath(input.seed, 4), [dictionary.length, dim])) as number[][]
  const chance = dictionaryRecovery(truth, random).mean
  return {
    input,
    cosines,
    chance,
    truth,
    dictionary,
    firing,
    similarity: [...recovery.similarity],
    match: [...recovery.match],
    meanSimilarity: recovery.mean,
    dead: state.dead,
    l0: state.l0,
    reconstruction: state.reconstruction,
    variance,
    coherence: (data.truth.extra?.['coherence'] as number | undefined) ?? Number.NaN,
  }
}
