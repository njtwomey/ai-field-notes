/**
 * The simulations behind the concentration specimens, composed from omai-engine: the summand laws are omai
 * distributions (Bernoulli, uniform, arcsine = Beta(½, ½), exponential, Pareto), the bounds are omai-engine/stats
 * (`chebyshevBound`, `hoeffdingBound`, `bernsteinBound`, `chernoffKlBound`, `mcDiarmidBound`), and the draws come
 * from seeded key paths.
 */
import { bernoulli, beta, binomial, type Distribution, exponential, pareto, uniform } from 'omai-engine/dists'
import { Generator, keyFromPath } from 'omai-engine/random'
import { bernsteinBound, chebyshevBound, chernoffKlBound, hoeffdingBound, mcDiarmidBound } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

export type SummandLaw = 'bernoulli' | 'uniform' | 'arcsine' | 'exponential' | 'pareto'

/** The Pareto law's shape α = 1.5 with scale 1: mean 3, infinite variance. */
const PARETO_ALPHA = 1.5

/** A summand law as an omai distribution. */
export function lawOf(law: SummandLaw, p: number): Distribution {
  switch (law) {
    case 'bernoulli':
      return bernoulli({ probs: p })
    case 'uniform':
      return uniform(0, 1)
    case 'arcsine':
      return beta(0.5, 0.5)
    case 'exponential':
      return exponential(1)
    case 'pareto':
      return pareto(PARETO_ALPHA, 1)
  }
}

/** The law's mean and variance (∞ for the Pareto law with α = 1.5). */
export function lawMoments(law: SummandLaw, p: number): { mean: number; variance: number } {
  if (law === 'pareto') return { mean: PARETO_ALPHA / (PARETO_ALPHA - 1), variance: Number.POSITIVE_INFINITY }
  const d = lawOf(law, p)
  return { mean: toFlat(d.mean())[0], variance: toFlat(d.variance())[0] }
}

/** Draws of a law; arcsine draws are sin²(πu/2) of uniform u (Beta(½, ½) by its quantile, faster than its sampler). */
function draw(g: Generator, law: SummandLaw, p: number, shape: [number, number]): ArrayLike<number> {
  if (law === 'arcsine') return toFlat(g.uniform(shape)).map((u) => Math.sin((Math.PI * u) / 2) ** 2)
  return toFlat(lawOf(law, p).sample(g.nextKey(), shape))
}

/** Sums of n draws, `count` of them: a binomial draw for Bernoulli summands, else draws summed in row chunks. */
function sums(g: Generator, law: SummandLaw, p: number, n: number, count: number): Float64Array {
  if (law === 'bernoulli') return Float64Array.from(toFlat(binomial(n, p).sample(g.nextKey(), [count])))
  const out = new Float64Array(count)
  const rows = Math.max(1, Math.floor(1_000_000 / n))
  for (let start = 0; start < count; start += rows) {
    const r = Math.min(rows, count - start)
    const draws = draw(g, law, p, [r, n])
    for (let i = 0; i < r; i++) {
      let s = 0
      for (let j = 0; j < n; j++) s += draws[i * n + j]
      out[start + i] = s
    }
  }
  return out
}

/** The four bounds on P(|X̄ₙ − μ| ≥ t) for a law on [0, 1] with mean μ and variance σ². */
export function tailBounds(t: number, n: number, mean: number, variance: number) {
  const side = (q: number) => (q >= 0 && q <= 1 ? chernoffKlBound(n, mean, q) : 0)
  return {
    chebyshev: chebyshevBound(variance / n, t),
    hoeffding: hoeffdingBound(n, t),
    bernstein: bernsteinBound(n, variance, 1, t),
    chernoff: Math.min(1, side(mean + t) + side(mean - t)),
  }
}

/** The deviations at which the tails are drawn: 60 points up to 0.5. */
export const TAIL_T = Array.from({ length: 60 }, (_, i) => (0.5 * (i + 1)) / 60)

/** Sample means of n draws over `trials` trials, their simulated two-sided tails at TAIL_T and the bounds there. */
export function concentrationStudy(seed: number, law: SummandLaw, p: number, n: number, trials: number) {
  const g = new Generator(keyFromPath(0, 'concentration', seed))
  const { mean, variance } = lawMoments(law, p)
  const means = sums(g, law, p, n, trials).map((s) => s / n)
  const empirical = TAIL_T.map((t) => {
    let k = 0
    for (const m of means) if (Math.abs(m - mean) >= t - 1e-12) k++
    return k / trials
  })
  const bounds = TAIL_T.map((t) => tailBounds(t, n, mean, variance))
  return {
    t: TAIL_T,
    empirical,
    chebyshev: bounds.map((b) => b.chebyshev),
    hoeffding: bounds.map((b) => b.hoeffding),
    bernstein: bounds.map((b) => b.bernstein),
    chernoff: bounds.map((b) => b.chernoff),
    means: Array.from(means),
    mean,
    variance,
  }
}

/** The deviations of the McDiarmid tail: 50 points up to 0.25. */
const MCDIARMID_T = Array.from({ length: 50 }, (_, i) => (0.25 * (i + 1)) / 50)

/**
 * Balls into bins: per trial, n balls each land in one of m bins uniformly; f is the fraction of empty bins, with
 * E f = (1 − 1/m)ⁿ. Moving one ball changes f by at most 1/m, so McDiarmid's bound has cᵢ = 1/m.
 */
export function mcdiarmidStudy(seed: number, balls: number, bins: number, trials: number) {
  const g = new Generator(keyFromPath(0, 'mcdiarmid', seed))
  const values = new Float64Array(trials)
  const hit = new Uint8Array(bins)
  const rows = Math.max(1, Math.floor(1_000_000 / balls))
  for (let start = 0; start < trials; start += rows) {
    const r = Math.min(rows, trials - start)
    const where = toFlat(g.integers(0, bins, [r, balls]))
    for (let i = 0; i < r; i++) {
      hit.fill(0)
      let filled = 0
      for (let j = 0; j < balls; j++) {
        const b = where[i * balls + j]
        if (hit[b] === 0) {
          hit[b] = 1
          filled++
        }
      }
      values[start + i] = (bins - filled) / bins
    }
  }
  const expected = (1 - 1 / bins) ** balls
  const c = new Float64Array(balls).fill(1 / bins)
  return {
    t: MCDIARMID_T,
    empirical: MCDIARMID_T.map((t) => {
      let k = 0
      for (const v of values) if (Math.abs(v - expected) >= t - 1e-12) k++
      return k / trials
    }),
    bound: MCDIARMID_T.map((t) => mcDiarmidBound(c, t)),
    values: Array.from(values),
    expected,
  }
}

/** Running means of `paths` paths of `length` draws, path after path. */
export function runningMeans(seed: number, law: SummandLaw, p: number, length: number, paths: number): Float64Array {
  const g = new Generator(keyFromPath(0, 'lln', seed))
  const draws = draw(g, law, p, [paths, length])
  const out = new Float64Array(paths * length)
  for (let r = 0; r < paths; r++) {
    let s = 0
    for (let i = 0; i < length; i++) {
      s += draws[r * length + i]
      out[r * length + i] = s / (i + 1)
    }
  }
  return out
}

/** `count` sums of n draws, standardised: √n (X̄ₙ − μ)/σ, or n^{1/3} (X̄ₙ − μ) for the Pareto law (the stable rate). */
export function standardisedSums(seed: number, law: SummandLaw, p: number, n: number, count: number): number[] {
  const g = new Generator(keyFromPath(0, 'clt', seed))
  const { mean, variance } = lawMoments(law, p)
  const scale = Number.isFinite(variance) ? Math.sqrt(n / variance) : n ** (1 / 3)
  return Array.from(sums(g, law, p, n, count), (s) => (s / n - mean) * scale)
}
