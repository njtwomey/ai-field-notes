/**
 * The simulation behind `TypeIErrorMaps`, run in the site's stage worker: the share of simulated experiments in which
 * the pooled and the Welch t-tests reject a true null, over a grid of designs (group 2's size by the ratio of its
 * standard deviation to group 1's).
 */

import { chisquare, keyFromPath, normal } from 'omai-engine/random'
import { stdtr } from 'omai-engine/numerics/special'
import {
  add,
  abs,
  div,
  less,
  mean,
  mul,
  neg,
  reshape,
  sqrt,
  square,
  sub,
  tensor,
  toArray,
  type Value,
} from 'omai-engine/tensor'

/** The design grid and the simulation's size. */
export interface MapsInput {
  readonly n1: number
  readonly alpha: number
  readonly reps: number
  readonly logRatios: readonly number[]
  readonly n2s: readonly number[]
  readonly seed: string
}

/** Rejection rates as [n₂ index][ratio index], for the pooled test and for Welch's. */
export interface Maps {
  readonly pooled: number[][]
  readonly welch: number[][]
}

/**
 * Both maps. Each group's sample mean and sample variance are drawn from their exact sampling laws, x̄ ~ N(0, sd²/n)
 * and (n − 1)s²/sd² ~ χ²ₙ₋₁, independent of each other (Cochran's theorem). Both t statistics depend on a sample only
 * through x̄ and s², so this is the same experiment as drawing the n values, at a cost that does not grow with n. Every
 * statistic has one row per ratio and one column per simulated experiment; both groups have mean 0, so every rejection
 * is a false positive.
 *
 * @param input - The design grid, the level, the number of experiments per cell and the seed.
 * @param progress - Called with the share of rows done.
 * @returns The two maps.
 */
export function typeIErrorMaps(input: MapsInput, progress: (fraction: number) => void): Maps {
  const { n1, alpha, reps, logRatios, n2s, seed } = input
  const rows = logRatios.length
  const shape = [rows, reps]
  // sd₂ / sd₁ as a column, broadcast across a row's experiments.
  const ratio = reshape(tensor(logRatios.map((l) => 2 ** l)), [rows, 1])
  const key = (...path: (string | number)[]) => keyFromPath(0, seed, ...path)

  // One group's x̄ and s² in every experiment, for a normal group of size n with mean 0 and standard deviation sd.
  const moments = (n: number, sd: Value | number, ...path: (string | number)[]) => ({
    m: mul(normal(key('mean', ...path), shape), div(sd, Math.sqrt(n))),
    v: mul(square(sd), div(chisquare(key('variance', ...path), shape, n - 1), n - 1)),
  })
  // The share of experiments in each row whose two-sided p-value 2 F_ν(−|t|) is below α.
  const rejectionRate = (t: Value, df: Value | number) =>
    toArray(mean(less(mul(2, stdtr(df, neg(abs(t)))), alpha), 1)) as number[]

  const pooled: number[][] = []
  const welch: number[][] = []
  n2s.forEach((n2, j) => {
    const g1 = moments(n1, 1, 'group-1', j)
    const g2 = moments(n2, ratio, 'group-2', j)
    const diff = sub(g1.m, g2.m)
    // Welch: each group's own variance, Welch–Satterthwaite degrees of freedom.
    const u = div(g1.v, n1)
    const w = div(g2.v, n2)
    const welchT = div(diff, sqrt(add(u, w)))
    const welchDf = div(square(add(u, w)), add(div(square(u), n1 - 1), div(square(w), n2 - 1)))
    // Pooled: one common variance, n₁ + n₂ − 2 degrees of freedom.
    const pooledVar = div(add(mul(n1 - 1, g1.v), mul(n2 - 1, g2.v)), n1 + n2 - 2)
    const pooledT = div(diff, sqrt(mul(pooledVar, 1 / n1 + 1 / n2)))
    pooled.push(rejectionRate(pooledT, n1 + n2 - 2))
    welch.push(rejectionRate(welchT, welchDf))
    progress((j + 1) / n2s.length)
  })
  return { pooled, welch }
}
