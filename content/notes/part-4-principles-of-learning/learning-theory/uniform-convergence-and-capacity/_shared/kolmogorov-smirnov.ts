/**
 * Kolmogorov–Smirnov tails for the uniform-convergence figures, composed from omai-engine's exact laws.
 */

import { ks2samp } from 'omai-engine/stats/tests'

/**
 * The exact tail P(D ≥ d) of the two-sample Kolmogorov–Smirnov statistic D for two samples of size m each, under the
 * null of one continuous law. For equal sizes D lives on the lattice j / m, so the tail at d is the exact p-value
 * `ks2samp` gives for any pair of samples whose statistic is j / m with j = ⌈m d⌉: the sample 0, 1, …, m − 1 against
 * the same shifted right by j − ½.
 *
 * @param d - The deviation, in [0, 1].
 * @param m - The size of each sample.
 * @returns P(D ≥ d).
 */
export function twoSampleTail(d: number, m: number): number {
  const j = Math.ceil(d * m - 1e-9)
  if (j <= 0) return 1
  if (j > m) return 0
  const base = Array.from({ length: m }, (_, i) => i)
  return ks2samp(
    base,
    base.map((v) => v + j - 0.5),
  ).pValue
}
