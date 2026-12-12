/**
 * Maximum-likelihood fits of several families to one sample, scored on a held-out sample and drawn as densities and
 * quantile–quantile points: a study composed from the engine's `fitDistribution` and the fitted distributions.
 */
import type { Distribution } from 'omai-engine/dists'
import { fitDistribution, type FitFamily, mean } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

/** One family's fit: its parameters, log-likelihood, AIC, held-out score, density on a grid and Q–Q points. */
export interface FamilyFit {
  readonly family: FitFamily
  readonly params: Readonly<Record<string, number>>
  readonly logLikelihood: number
  readonly aic: number
  /** Mean log density of the held-out sample, in nats per point. */
  readonly heldOut: number
  readonly density: number[]
  /** Fitted quantiles at the plotting positions (i − ½)/n, against the sorted sample. */
  readonly qq: { readonly theoretical: number[]; readonly empirical: number[] }
}

/** The mean held-out log density of a distribution (−∞ when a held-out point is outside its support). */
export function heldOutScore(dist: Distribution, test: readonly number[]): number {
  return mean(toFlat(dist.logProb([...test])))
}

/**
 * Fit each family by maximum likelihood to `train` and score it on `test`.
 *
 * @param train - The sample the fits use.
 * @param test - A held-out sample from the same source.
 * @param families - The families to fit.
 * @param grid - Where to evaluate each fitted density.
 */
export function fitFamilies(
  train: readonly number[],
  test: readonly number[],
  families: readonly FitFamily[],
  grid: readonly number[],
): FamilyFit[] {
  const sorted = [...train].sort((a, b) => a - b)
  const positions = sorted.map((_, i) => (i + 0.5) / sorted.length)
  return families.map((family) => {
    const fit = fitDistribution([...train], family)
    const dist = fit.distribution
    return {
      family,
      params: fit.params,
      logLikelihood: fit.logLikelihood,
      aic: fit.aic,
      heldOut: heldOutScore(dist, test),
      density: Array.from(toFlat(dist.prob([...grid]))),
      qq: { theoretical: Array.from(toFlat(dist.ppf(positions))), empirical: sorted },
    }
  })
}
