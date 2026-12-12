/**
 * The ensemble study of the reward-model over-optimisation figure: M proxy reward models fitted to independent sets of
 * synthetic comparisons (from `reward-model.ts`), combined into one score (one member, the mean, the minimum, or the
 * mean minus a multiple of the standard deviation), and optimised on a fixed pool of responses in two ways: best-of-n
 * selection and the KL-regularised optimum, which reweights the pool by exp(score / β). Both distributions over the pool
 * are exact, so their expected gold reward and their KL divergence from uniform sampling of the pool need no sampling.
 * Composed from omai-engine calls (keyed normal and Gumbel draws, `preferenceRewardModel`, `logSumExpOf`).
 */
import { logSumExpOf } from 'omai-engine/base'
import { keyFromPath, normal } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import {
  bestOfNWeights,
  fitBradleyTerry,
  gold,
  HELD_OUT,
  NS,
  POOL,
  quadratic,
  sortedPool,
  syntheticPreferences,
  type Preferences,
} from './reward-model.ts'

/** How the members' scores are combined into the score that is optimised. */
export type Combine = 'single' | 'mean' | 'min' | 'penalised'

/** Input of {@link ensembleStudy}. */
export interface EnsembleInput {
  readonly proxy: 'linear' | 'quadratic'
  /** Comparisons per member. */
  readonly comparisons: number
  /** Label noise: the Bradley–Terry temperature T. */
  readonly temperature: number
  /** Ensemble size M. */
  readonly members: number
  readonly seed: number
}

/** The fitted members on the shared pool. */
export interface EnsembleStudy {
  /** T times each member's score of each pool response (M rows of POOL). */
  readonly scores: number[][]
  /** The gold reward of each pool response. */
  readonly gold: number[]
  /** Held-out pair accuracy of each member, and of the gold reward itself (the ceiling the label noise sets). */
  readonly accuracy: number[]
  readonly ceiling: number
}

const identity = (x: ArrayLike<number>): number[] => [x[0], x[1]]

/** The share of pairs whose chosen response scores higher than the rejected one. */
function pairAccuracy(score: (x: ArrayLike<number>) => number, data: Preferences): number {
  return data.chosen.filter((c, i) => score(c) > score(data.rejected[i])).length / data.chosen.length
}

/**
 * Fit M proxies, member m to its own N comparisons, and score the pool with each.
 *
 * @param input - The proxy's features, N, T, M and the seed.
 * @returns The members' scores, the gold rewards and the held-out accuracies.
 */
export function ensembleStudy(input: EnsembleInput): EnsembleStudy {
  const { comparisons, temperature, members, seed } = input
  const features = input.proxy === 'quadratic' ? quadratic : identity
  const held = syntheticPreferences(seed, 'held-out', HELD_OUT, temperature)
  const flat = toFlat(normal(keyFromPath(seed, 'overoptimisation', 'pool'), [POOL, 2]))
  const pool = Array.from({ length: POOL }, (_, i) => [flat[2 * i], flat[2 * i + 1]])
  const scores: number[][] = []
  const accuracy: number[] = []
  for (let m = 0; m < members; m++) {
    // Member 0 uses the same comparisons as the reward-models figure; the others draw their own.
    const part = m === 0 ? 'comparisons' : `comparisons-${m}`
    const model = fitBradleyTerry(syntheticPreferences(seed, part, comparisons, temperature), features)
    // Bradley–Terry estimates g / T, so T times the score is in the gold reward's units.
    scores.push(pool.map((x) => temperature * model.score(x)))
    accuracy.push(pairAccuracy(model.score, held))
  }
  return { scores, gold: pool.map(gold), accuracy, ceiling: pairAccuracy(gold, held) }
}

/** The combined score of each pool response: member 0, the mean, the minimum, or the mean minus λ standard deviations. */
export function combineScores(scores: readonly (readonly number[])[], combine: Combine, lambda: number): number[] {
  const M = scores.length
  return scores[0].map((_, i) => {
    if (combine === 'single') return scores[0][i]
    let mean = 0
    let min = Infinity
    for (let m = 0; m < M; m++) {
      mean += scores[m][i] / M
      min = Math.min(min, scores[m][i])
    }
    if (combine === 'mean') return mean
    if (combine === 'min') return min
    let v = 0
    for (let m = 0; m < M; m++) v += (scores[m][i] - mean) ** 2 / M
    return mean - lambda * Math.sqrt(v)
  })
}

/** One optimiser's curve: √KL from uniform sampling of the pool, and the expected optimised score and gold reward. */
export interface Curve {
  readonly d: number[]
  readonly score: number[]
  readonly gold: number[]
  /** The index of the gold peak. */
  readonly peak: number
}

/** Expectations of a distribution w over the pool: Σ w s, Σ w g and KL(w ‖ uniform) = Σ w log(w M). */
function moments(w: readonly number[], s: readonly number[], g: readonly number[]) {
  const M = w.length
  let score = 0
  let goldMean = 0
  let kl = 0
  w.forEach((v, i) => {
    score += v * s[i]
    goldMean += v * g[i]
    if (v > 0) kl += v * Math.log(v * M)
  })
  return { score, gold: goldMean, kl: Math.max(kl, 0) }
}

const peakOf = (gold: readonly number[]) => gold.reduce((best, v, i) => (v > gold[best] ? i : best), 0)

/** Best-of-n on the pool for each n in NS: exact rank weights, gains measured from n = 1. */
export function bestOfNCurve(score: readonly number[], goldScore: readonly number[]): Curve {
  const sorted = sortedPool(score, goldScore)
  const pts = NS.map((n) => moments(bestOfNWeights(sorted.p.length, n), sorted.p, sorted.g))
  const gold = pts.map((p) => p.gold - pts[0].gold)
  return { d: pts.map((p) => Math.sqrt(p.kl)), score: pts.map((p) => p.score - pts[0].score), gold, peak: peakOf(gold) }
}

/** The inverse temperatures 1/β of the KL-regularised curve, log-spaced from 0 (uniform). */
export const INVERSE_BETAS = [0, ...Array.from({ length: 64 }, (_, i) => 0.02 * 10 ** (i / 18))]

/** The KL-regularised optimum w ∝ exp(score / β) on the pool, for each β, gains measured from uniform sampling. */
export function tiltedCurve(score: readonly number[], goldScore: readonly number[]): Curve {
  const pts = INVERSE_BETAS.map((k) => {
    const logits = score.map((s) => k * s)
    const lse = logSumExpOf(logits)
    return moments(
      logits.map((l) => Math.exp(l - lse)),
      score,
      goldScore,
    )
  })
  const gold = pts.map((p) => p.gold - pts[0].gold)
  return { d: pts.map((p) => Math.sqrt(p.kl)), score: pts.map((p) => p.score - pts[0].score), gold, peak: peakOf(gold) }
}
