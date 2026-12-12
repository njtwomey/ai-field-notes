/**
 * Bayesian logistic regression by the Laplace approximation, for the figure of the Bayesian logistic regression note:
 * omai's `bayesianLogistic` with the prior w ~ N(0, v I) on every weight, the bias included. The helpers read its
 * posterior with the bias first, [b, w₁, w₂, …], the order the figure draws boundary lines in.
 */
import { bayesianLogistic, type BayesianLogisticParams, type BayesianLogisticVerbs } from 'omai-engine/linear'
import type { Key } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

export type Rows = number[][]

/** The fitted Laplace posterior, and its mean with the bias first. */
export type LaplacePosterior = {
  readonly model: BayesianLogisticVerbs
  readonly params: BayesianLogisticParams
  /** The posterior mean (the mode), [b, w₁, w₂, …]. */
  readonly mean: number[]
}

/** The engine's weight order [w₁, …, w_d, b] rearranged to [b, w₁, …, w_d]. */
const biasFirst = (w: readonly number[]): number[] => [w[w.length - 1], ...w.slice(0, -1)]

/**
 * The Laplace approximation to the posterior of logistic regression with prior N(0, v I) on the bias and every weight.
 *
 * @param x - Feature rows (no constant column).
 * @param y - Labels in {0, 1}.
 * @param priorVariance - v, the prior variance of every weight and of the bias.
 */
export function laplaceLogistic(x: Rows, y: number[], priorVariance: number): LaplacePosterior {
  const fitted = bayesianLogistic({ priorVariance, interceptPriorVariance: priorVariance }).fit({ x, y })
  return { model: fitted, params: fitted.params, mean: biasFirst(fitted.params.mean) }
}

/** The mean and variance of the latent score a = wᵀx̃ under the posterior, at each row (no constant column). */
export function latentMoments(post: LaplacePosterior, x: Rows): { mean: number[]; variance: number[] } {
  const m = post.model.latentMoments(x)
  return { mean: Array.from(toFlat(m.mean)), variance: Array.from(toFlat(m.variance)) }
}

/** The probability of class 1 at each row: the plug-in σ(μ) of the mode, MacKay's σ(κμ), or a Monte Carlo average. */
export function predictive(
  post: LaplacePosterior,
  x: Rows,
  method: 'plugin' | 'probit' | 'monteCarlo',
  draws?: { readonly key: Key; readonly count: number },
): number[] {
  const p = toArray(post.model.predictProba(x, { method, draws: draws?.count, key: draws?.key })) as Rows
  return p.map((row) => row[1])
}

/** `count` weight vectors drawn from the Laplace posterior, as rows [bias, w₁, w₂, …]. */
export function posteriorDraws(post: LaplacePosterior, key: Key, count: number): Rows {
  if (count === 0) return []
  return (toArray(post.model.sample(key, count)) as Rows).map(biasFirst)
}
