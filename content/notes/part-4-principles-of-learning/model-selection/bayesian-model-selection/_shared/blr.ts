/**
 * Shared problems for the Bayesian model selection figures. Everything composes engine calls: the data are uniform
 * inputs on $[-1, 1]$ with Gaussian noise around a known function, the models are Bayesian polynomial regressions fitted
 * by `bayesianLinearFit` on a `polynomialFeatures` design, the posterior draws come from `multivariateNormal`, and the
 * predictive criteria are `waic` and `psisLoo`.
 */
import { multivariateNormal, normal } from 'omai-engine/dists'
import { ridgeDegreesOfFreedom } from 'omai-engine/learn'
import { polynomialFeatures } from 'omai-engine/learn/preprocessing'
import { bayesianLinearFit, designOf, posteriorPredictive, type BayesianPosterior } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import {
  add,
  item,
  matmul,
  mean,
  mul,
  reshape,
  sin,
  sqrt,
  sub,
  sum,
  tensor,
  toFlat,
  transpose,
  type Tensor,
} from 'omai-engine/tensor'

/** The regression functions on $[-1, 1]$: $\sin(\pi x)$, which no polynomial equals, and the cubic $x^3 - x$. */
export const TARGETS = {
  sine: (x: Tensor) => sin(mul(x, Math.PI)) as Tensor,
  cubic: (x: Tensor) => sub(mul(mul(x, x), x), x) as Tensor,
}
export type Target = keyof typeof TARGETS

/** $n$ points of $y = f(x) + \sigma\varepsilon$ with $x$ uniform on $[-1, 1]$ (sorted); `x` is $n \times 1$. */
export function drawData(s: Generator | string, n: number, noise: number, target: Target = 'sine') {
  const gen = typeof s === 'string' ? new Generator(keyFromPath(0, s)) : s
  const xv = tensor(toFlat(gen.uniform([n], -1, 1)).sort((a, b) => a - b))
  const y = add(TARGETS[target](xv), gen.normal([n], 0, noise)) as Tensor
  return { x: reshape(xv, [n, 1]) as Tensor, y }
}

/** The polynomial design $[1, x, \dots, x^d]$ (with `bias`, the default) of the inputs, fitted on `x` itself. */
export function design(x: Tensor, degree: number, bias = true) {
  const pf = polynomialFeatures({ degree, includeBias: bias }).fit({ x })
  return { X: pf.transform(x), map: (z: Tensor) => pf.transform(z) }
}

/**
 * The evidence of a Bayesian linear model at given precisions, with the posterior over the weights: the log evidence,
 * its split into the best-fit log likelihood and the log Occam factor, and the effective number of parameters.
 */
export interface LinearEvidence {
  /** The log evidence $\ln p(\yvec \mid \alpha, \beta)$. */
  readonly logEvidence: number
  /** The best-fit log likelihood $\ln p(\yvec \mid \mvec_N, \beta)$. */
  readonly bestFitLogLikelihood: number
  /** The log Occam factor: the log evidence minus the best-fit log likelihood. */
  readonly logOccamFactor: number
  /** The effective number of parameters $\gamma = \sum_i \beta\lambda_i / (\alpha + \beta\lambda_i)$. */
  readonly gamma: number
  /** The posterior mean $\mvec_N$, $M$ values. */
  readonly mean: Tensor
  /** The posterior covariance $\Amat^{-1}$, $M \times M$. */
  readonly covariance: Tensor
  readonly alpha: number
  readonly beta: number
  /** The engine's posterior, for the predictive. */
  readonly posterior: BayesianPosterior
}

/** The evidence of the design `X` (basis functions, one row per point) at prior precision $\alpha$ and noise precision $\beta$. */
export function linearEvidence(X: Tensor, y: Tensor, alpha: number, beta: number): LinearEvidence {
  const posterior = bayesianLinearFit(designOf({ x: X, y }, 'blr'), { alpha, beta })
  const m = tensor(posterior.mean)
  const bestFitLogLikelihood = item(sum(normal(matmul(X, m), 1 / Math.sqrt(beta)).logProb(y)))
  return {
    logEvidence: posterior.logEvidence,
    bestFitLogLikelihood,
    logOccamFactor: posterior.logEvidence - bestFitLogLikelihood,
    // gamma is the degrees of freedom of the ridge fit with penalty alpha / beta.
    gamma: ridgeDegreesOfFreedom(X, alpha / beta),
    mean: m,
    covariance: tensor(posterior.covariance),
    alpha,
    beta,
    posterior,
  }
}

/** The pointwise log-likelihood $\log p(y_i \mid \wvec^{(s)})$ of $S$ posterior draws, $S \times n$. */
export function logLikDraws(ev: LinearEvidence, X: Tensor, y: Tensor, draws: number, seed: string) {
  const W = multivariateNormal(ev.mean, { covariance: ev.covariance }).sample(keyFromPath(0, seed), [draws])
  const pred = matmul(W, transpose(X))
  return normal(pred, 1 / Math.sqrt(ev.beta)).logProb(y) as Tensor
}

/** The posterior mean $\Phimat\mvec_N$ of the regression function at the rows of a design. */
export function posteriorMean(ev: LinearEvidence, X: Tensor) {
  return matmul(X, ev.mean) as Tensor
}

/** The pointwise log-likelihood at the posterior mean, $n$ values. */
export function logLikAtMean(ev: LinearEvidence, X: Tensor, y: Tensor) {
  return normal(matmul(X, ev.mean), 1 / Math.sqrt(ev.beta)).logProb(y) as Tensor
}

/**
 * The log density the posterior predictive $\Gauss(\phivec^\top\mvec_N, \beta^{-1} + \phivec^\top\Amat^{-1}\phivec)$
 * gives each point of a sample, $m$ values.
 */
export function predictiveLogDensity(ev: LinearEvidence, Xnew: Tensor, ynew: Tensor) {
  const p = posteriorPredictive(ev.posterior, Xnew, ev.beta)
  return normal(tensor(p.mean), sqrt(tensor(p.variance))).logProb(ynew) as Tensor
}

/**
 * The true elpd of a fitted model on $n$ new points: $n$ times the mean log predictive density on a large fresh sample
 * from the same generator.
 */
export function trueElpd(ev: LinearEvidence, Xfresh: Tensor, yfresh: Tensor, n: number) {
  return n * item(mean(predictiveLogDensity(ev, Xfresh, yfresh)))
}

/** The evidence of a polynomial model of degree $d$ at prior precision $\alpha$ and noise precision $\beta$. */
export function polynomialEvidence(x: Tensor, y: Tensor, degree: number, alpha: number, beta: number) {
  const { X, map } = design(x, degree)
  return { X, map, ev: linearEvidence(X, y, alpha, beta) }
}

export const flat = (t: unknown) => Array.from(toFlat(t as Tensor))
export const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? Number(v.toPrecision(digits)).toString() : '—')
