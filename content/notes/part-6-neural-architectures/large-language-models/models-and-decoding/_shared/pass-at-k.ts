/**
 * The pass@k estimators of the language-model-evaluation note, and their mean and spread over repeated draws.
 *
 * `passAtK` stands in for the missing engine function of the same name (OMAI_ENGINE_GAPS.md, SP-1:
 * `passAtK(n, c, k)` and `passAtKExact(p, k)` in `omai-engine/metrics`); the moments sum over the engine's binomial
 * distribution.
 */
import { binomial } from 'omai-engine/dists'
import { toFlat } from 'omai-engine/tensor'

/**
 * The unbiased pass@k estimate from n samples of which c pass: 1 − C(n − c, k) / C(n, k), computed as a product.
 *
 * @param n - Samples drawn.
 * @param c - Samples that passed.
 * @param k - The budget k (at most n).
 * @returns The estimate.
 */
export function passAtK(n: number, c: number, k: number): number {
  if (n - c < k) return 1
  let fail = 1
  for (let i = n - c + 1; i <= n; i++) fail *= 1 - k / i
  return 1 - fail
}

/** The plug-in estimate 1 − (1 − c/n)^k. */
export const passAtKPlugIn = (n: number, c: number, k: number) => 1 - (1 - c / n) ** k

/** The true pass@k of a problem whose samples pass with probability p: 1 − (1 − p)^k. */
export const passAtKExact = (p: number, k: number) => 1 - (1 - p) ** k

/** Mean and standard deviation of an estimator of pass@k over repeated draws. */
export interface Moments {
  readonly mean: number
  readonly sd: number
}

/**
 * Mean and spread of the two estimators from n samples, and of the direct estimate from exactly k samples (whether
 * any of them passed), when each sample passes with probability p.
 *
 * @param n - Samples drawn per problem.
 * @param p - Probability that one sample passes.
 * @param k - The budget k (at most n).
 * @returns The moments of the unbiased, plug-in and direct estimators.
 */
export function estimatorMoments(
  n: number,
  p: number,
  k: number,
): { unbiased: Moments; plugIn: Moments; direct: Moments } {
  const cs = Array.from({ length: n + 1 }, (_, c) => c)
  const pmf = toFlat(binomial(n, p).prob(cs)) as number[]
  const moments = (f: (c: number) => number): Moments => {
    let m = 0
    let m2 = 0
    cs.forEach((c) => {
      const v = f(c)
      m += (pmf[c] ?? 0) * v
      m2 += (pmf[c] ?? 0) * v * v
    })
    return { mean: m, sd: Math.sqrt(Math.max(0, m2 - m * m)) }
  }
  const q = passAtKExact(p, k)
  return {
    unbiased: moments((c) => passAtK(n, c, k)),
    plugIn: moments((c) => passAtKPlugIn(n, c, k)),
    direct: { mean: q, sd: Math.sqrt(q * (1 - q)) },
  }
}
