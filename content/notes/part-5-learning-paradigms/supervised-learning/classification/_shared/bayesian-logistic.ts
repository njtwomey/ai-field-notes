/**
 * Bayesian logistic regression by the Laplace approximation, composed from engine calls. It stands in for a missing
 * engine estimator (OMAI_ENGINE_GAPS.md, section classification-1, `bayesianLogistic`).
 *
 * The prior is w ~ N(0, v I) on every weight, the bias included: each row gains a leading 1. The mode is the engine's
 * L2-penalised binomial GLM (`linearModel`), the precision is the autodiff Hessian of the negative log posterior at
 * the mode, and the predictive averages the logistic function over the Gaussian latent score, either by MacKay's
 * probit approximation or by Monte Carlo over posterior weight draws.
 */
import { hessian } from 'omai-engine/autodiff'
import { multivariateNormal } from 'omai-engine/dists'
import { linearModel } from 'omai-engine/linear'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { inv } from 'omai-engine/numerics/linalg'
import { expit } from 'omai-engine/numerics/special'
import type { Key } from 'omai-engine/random'
import { add, matmul, mean, mul, sum, tensor, toArray, toFlat, transpose, type Value } from 'omai-engine/tensor'

export type Rows = number[][]

/** The Laplace posterior N(mean, covariance) over the weights (bias first). */
export type LaplacePosterior = {
  mean: number[]
  covariance: number[][]
  /** The negative log posterior's Hessian at the mode: Xᵀ S X + I / v. */
  precision: number[][]
}

/** Rows with a leading constant 1, whose weight is the bias. */
export const withOne = (x: Rows): Rows => x.map((r) => [1, ...r])

/**
 * The Laplace approximation to the posterior of logistic regression with prior N(0, v I).
 *
 * @param x - Feature rows (no constant column).
 * @param y - Labels in {0, 1}.
 * @param priorVariance - v, the prior variance of every weight.
 */
export function laplaceLogistic(x: Rows, y: number[], priorVariance: number): LaplacePosterior {
  const rows = withOne(x)
  const n = rows.length
  // The engine's objective is the mean log loss + (alpha / 2) |w|², so alpha = 1 / (n v) gives the summed log loss
  // + |w|² / (2 v), the negative log posterior.
  const fit = linearModel({ family: 'binomial', alpha: 1 / (n * priorVariance), fitIntercept: false }).fit({
    x: rows,
    y,
  })
  const mode = fit.params.coef
  const X = tensor(rows)
  const Y = tensor(y)
  const negLogPosterior = (w: Value): Value =>
    add(binaryCrossEntropyWithLogits(matmul(X, w), Y, { reduction: 'sum' }), mul(0.5 / priorVariance, sum(mul(w, w))))
  const precision = toArray(hessian(negLogPosterior)(mode)) as Rows
  return { mean: mode, covariance: toArray(inv(precision)) as Rows, precision }
}

/** The mean and variance of the latent score a = wᵀx̃ under the posterior, at each row (no constant column). */
export function latentMoments(post: LaplacePosterior, x: Rows): { mean: number[]; variance: number[] } {
  const X = tensor(withOne(x))
  const mu = toFlat(matmul(X, tensor(post.mean)))
  // Row-wise x̃ᵀ Σ x̃: (X Σ) ⊙ X summed along each row.
  const variance = toFlat(sum(mul(matmul(X, tensor(post.covariance)), X), 1))
  return { mean: mu, variance }
}

/** The plug-in probability σ(μ) of the mode. */
export const pluginProbability = (mu: number[]): number[] => toFlat(expit(mu))

/** MacKay's moderated output σ(κ μ), κ = (1 + π s² / 8)^(−1/2): the probit approximation to E[σ(a)], a ~ N(μ, s²). */
export function moderatedProbability(mu: number[], variance: number[]): number[] {
  return toFlat(expit(mu.map((m, i) => m / Math.sqrt(1 + (Math.PI * variance[i]) / 8))))
}

/** `count` weight vectors drawn from the Laplace posterior, as rows [bias, w₁, w₂, …]. */
export function posteriorDraws(post: LaplacePosterior, key: Key, count: number): Rows {
  if (count === 0) return []
  return toArray(multivariateNormal(post.mean, { covariance: post.covariance }).sample(key, [count])) as Rows
}

/** The Monte Carlo predictive (1/S) Σ_s σ(w_sᵀx̃) at each row, from weight draws. */
export function monteCarloProbability(draws: Rows, x: Rows): number[] {
  if (draws.length === 0) return x.map(() => Number.NaN)
  const scores = matmul(tensor(withOne(x)), transpose(tensor(draws)))
  return toFlat(mean(expit(scores), 1))
}
