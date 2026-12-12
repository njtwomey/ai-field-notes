/**
 * The reward-overoptimisation study: synthetic preference pairs labelled by a gold reward, a Bradley–Terry proxy reward
 * fitted to them, and the exact expected rewards of best-of-n sampling from a pool. Composed from omai-engine calls
 * (keyed normal and Gumbel draws, the Bradley–Terry `preferenceRewardModel`); the best-of-n rank weights and the
 * KL bound are closed forms.
 */
import { preferenceRewardModel } from 'omai-engine/agents'
import { gumbel, keyFromPath, normal } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/**
 * The gold reward of a response with features x = (x₁, x₂): it rises with both features, but less when both are large
 * at once, and it peaks at x₁ = x₂ = 1/0.9.
 */
export const gold = (x: ArrayLike<number>): number =>
  x[0] + x[1] - 0.4 * x[0] * x[1] - 0.25 * (x[0] * x[0] + x[1] * x[1])
export const GOLD_OPTIMUM = 1 / 0.9

/** Every monomial of degree at most 2, so a quadratic proxy can represent the gold reward exactly. */
export const quadratic = (x: ArrayLike<number>): number[] => [x[0], x[1], x[0] * x[0], x[0] * x[1], x[1] * x[1]]
const identity = (x: ArrayLike<number>): number[] => [x[0], x[1]]

/** Preference pairs of two-dimensional responses, rows of the chosen and of the rejected response. */
export interface Preferences {
  readonly chosen: number[][]
  readonly rejected: number[][]
}

/**
 * n random pairs of standard-normal responses, labelled under the Bradley–Terry model at temperature T: response a
 * beats b when g(a)/T + G_a > g(b)/T + G_b, with G_a and G_b standard Gumbel draws.
 */
export function syntheticPreferences(seed: number, part: string, n: number, temperature: number): Preferences {
  const points = toFlat(normal(keyFromPath(seed, 'overoptimisation', part, 'points'), [2 * n, 2]))
  const noise = toFlat(gumbel(keyFromPath(seed, 'overoptimisation', part, 'noise'), [2 * n]))
  const chosen: number[][] = []
  const rejected: number[][] = []
  for (let i = 0; i < n; i++) {
    const a = [points[4 * i], points[4 * i + 1]]
    const b = [points[4 * i + 2], points[4 * i + 3]]
    const aWins = gold(a) / temperature + noise[2 * i] > gold(b) / temperature + noise[2 * i + 1]
    chosen.push(aWins ? a : b)
    rejected.push(aWins ? b : a)
  }
  return { chosen, rejected }
}

/**
 * A Bradley–Terry reward linear in the features φ(x), fitted by omai-engine's `preferenceRewardModel` (ridge-penalised
 * logistic regression without an intercept) on the feature differences φ(chosen) − φ(rejected).
 *
 * @returns The weights and the score w·φ(x).
 */
export function fitBradleyTerry(
  data: Preferences,
  features: (x: ArrayLike<number>) => number[] = identity,
  l2 = 1e-2,
): { weights: number[]; score: (x: ArrayLike<number>) => number } {
  // The penalty (l2/2)‖w‖² on the summed log loss is alpha = l2/n on the engine's mean over the n pairs.
  const differences = data.chosen.map((c, i) => {
    const a = features(c)
    const b = features(data.rejected[i])
    return a.map((v, k) => v - b[k])
  })
  const model = preferenceRewardModel({ alpha: l2 / data.chosen.length }).fit(
    differences,
    differences.map(() => 1),
  )
  const weights = [...model.weights]
  return { weights, score: (z) => model.reward(features(z)) }
}

/** The usual best-of-n KL formula, log n − (n − 1)/n, an upper bound on the divergence from the base policy. */
export const bestOfNKl = (n: number): number => Math.log(n) - (n - 1) / n

/** The probability that the response of rank i (ascending) among M is the best of n drawn without replacement. */
export function bestOfNWeights(M: number, n: number): number[] {
  const logW = new Array<number>(M).fill(-Infinity)
  logW[n - 1] = 0
  for (let i = n + 1; i <= M; i++) logW[i - 1] = logW[i - 2] + Math.log(i - 1) - Math.log(i - n)
  const top = logW[M - 1]
  const w = logW.map((v) => Math.exp(v - top))
  const total = w.reduce((a, b) => a + b, 0)
  return w.map((v) => v / total)
}

/** The pool sorted by proxy, with tied proxies sharing their mean gold reward. */
export function sortedPool(proxy: readonly number[], goldScore: readonly number[]) {
  const order = proxy.map((_, i) => i).sort((a, b) => proxy[a] - proxy[b])
  const p = order.map((i) => proxy[i])
  const g = order.map((i) => goldScore[i])
  for (let start = 0; start < p.length;) {
    let end = start + 1
    while (end < p.length && p[end] === p[start]) end++
    if (end - start > 1) {
      const mean = g.slice(start, end).reduce((a, b) => a + b, 0) / (end - start)
      g.fill(mean, start, end)
    }
    start = end
  }
  return { order, p, g }
}

/** The exact expected proxy and gold rewards of the best of n from a pool sorted by `sortedPool`. */
export function bestOfNPoint(pool: { p: readonly number[]; g: readonly number[] }, n: number) {
  const w = bestOfNWeights(pool.p.length, n)
  let proxy = 0
  let goldMean = 0
  w.forEach((v, i) => {
    proxy += v * pool.p[i]
    goldMean += v * pool.g[i]
  })
  return { n, kl: bestOfNKl(n), proxy, gold: goldMean, weights: w }
}

/** Responses in the pool that best-of-n draws from. */
export const POOL = 4096
/** The largest n offered. */
export const MAX_N = 1024
/** Held-out comparisons for the pair accuracy. */
export const HELD_OUT = 2000
/** Half-width of the feature-space panel. */
export const SPAN = 3.5
/** The values of n on the curve: about eight per doubling, each once. */
export const NS = [...new Set(Array.from({ length: 81 }, (_, i) => Math.round(2 ** (i / 8))))]

/** The share of pairs whose chosen response scores higher than the rejected one. */
function pairAccuracy(score: (x: ArrayLike<number>) => number, data: Preferences): number {
  const right = data.chosen.filter((c, i) => score(c) > score(data.rejected[i])).length
  return right / data.chosen.length
}

/** Everything the overoptimisation figure draws for one proxy fit. */
export interface OveroptimisationStudy {
  /** The pool, POOL rows of (x₁, x₂). */
  readonly pool: number[][]
  /** T times the proxy score of each pool response, and its gold reward. */
  readonly proxyScore: number[]
  readonly goldScore: number[]
  /** √KL bound, and the proxy and gold gains over n = 1, for each n in NS. */
  readonly d: number[]
  readonly proxyGain: number[]
  readonly goldGain: number[]
  /** The expected proxy and gold rewards at n = 1. */
  readonly base: { readonly proxy: number; readonly gold: number }
  /** The index in NS of the gold peak. */
  readonly peak: number
  /** Best-of-n's mean response for each n in NS. */
  readonly path: number[][]
  readonly grid: number[]
  /** T times the proxy score on grid × grid (rows along x₂). */
  readonly proxyField: number[][]
  /** The proxy's level lines at the pool's 50th, 90th, 99th and 99.9th percentiles. */
  readonly levels: number[]
  /** Held-out pair accuracy of the proxy and of the gold reward itself. */
  readonly accuracy: number
  readonly ceiling: number
}

/** Best-of-n's mean response: the pool sorted by proxy, weighted by each rank's chance of winning. */
export function meanResponse(
  pool: readonly (readonly number[])[],
  order: readonly number[],
  weights: readonly number[],
) {
  let x1 = 0
  let x2 = 0
  order.forEach((i, rank) => {
    x1 += weights[rank] * pool[i][0]
    x2 += weights[rank] * pool[i][1]
  })
  return [x1, x2]
}

/**
 * Fit the proxy to N comparisons at temperature T and trace best-of-n on the pool.
 *
 * @param options - The proxy's features, the comparisons N, the label noise T and the seed.
 * @returns The study.
 */
export function overoptimisationStudy(options: {
  readonly proxy: 'linear' | 'quadratic'
  readonly comparisons: number
  readonly temperature: number
  readonly seed: number
}): OveroptimisationStudy {
  const { comparisons, temperature, seed } = options
  const features = options.proxy === 'quadratic' ? quadratic : identity
  const model = fitBradleyTerry(syntheticPreferences(seed, 'comparisons', comparisons, temperature), features)
  const held = syntheticPreferences(seed, 'held-out', HELD_OUT, temperature)
  const flat = toFlat(normal(keyFromPath(seed, 'overoptimisation', 'pool'), [POOL, 2]))
  const pool = Array.from({ length: POOL }, (_, i) => [flat[2 * i], flat[2 * i + 1]])
  // The proxy is scaled by T: the Bradley–Terry fit estimates g / T, so T times it is in the gold reward's units.
  const proxyScore = pool.map((x) => temperature * model.score(x))
  const goldScore = pool.map(gold)
  const sorted = sortedPool(proxyScore, goldScore)
  const points = NS.map((n) => bestOfNPoint(sorted, n))
  const base = points[0]
  let peak = 0
  points.forEach((p, i) => {
    if (p.gold > points[peak].gold) peak = i
  })
  const grid = Array.from({ length: 71 }, (_, i) => -SPAN + (2 * SPAN * i) / 70)
  return {
    pool,
    proxyScore,
    goldScore,
    d: points.map((p) => Math.sqrt(p.kl)),
    proxyGain: points.map((p) => p.proxy - base.proxy),
    goldGain: points.map((p) => p.gold - base.gold),
    base: { proxy: base.proxy, gold: base.gold },
    peak,
    path: points.map((p) => meanResponse(pool, sorted.order, p.weights)),
    grid,
    proxyField: grid.map((b) => grid.map((a) => temperature * model.score([a, b]))),
    levels: [0.5, 0.9, 0.99, 0.999].map((q) => sorted.p[Math.floor(q * (POOL - 1))]),
    accuracy: pairAccuracy(model.score, held),
    ceiling: pairAccuracy(gold, held),
  }
}
