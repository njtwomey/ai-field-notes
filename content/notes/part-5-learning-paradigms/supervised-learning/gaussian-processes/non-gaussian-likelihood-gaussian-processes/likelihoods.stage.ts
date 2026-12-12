/**
 * The fits behind the figures of the non-Gaussian-likelihood note, in the site's stage worker. Robust regression: an
 * exact GP with a Gaussian likelihood (omai-engine `gpRegression`) beside a GP with a Student-t likelihood (`svgp`
 * with its inducing inputs held on the training inputs, which is the full variational GP). Counts: a Poisson GP with a
 * log link (`svgp`) beside a Gaussian GP fitted to the raw counts. Kernels and likelihood parameters are held fixed,
 * so the figures show what the likelihood alone changes.
 */

import { gpRegression, svgp, type SvgpVerbs } from 'omai-engine/gp'
import { rbfKernel, scaleKernel } from 'omai-engine/kernels'
import { foldIn, key, poissonEach } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'

/** The prediction grid of both figures. */
export const ROBUST_GRID = toFlat(linspace(-5, 5, 101))
export const COUNT_GRID = toFlat(linspace(0, 10, 101))

/** A posterior summary on a grid: the latent mean and standard deviation. */
export interface LatentSummary {
  readonly mean: number[]
  readonly sd: number[]
}

/** The inputs of {@link robustFits}. */
export interface RobustInput {
  readonly x: readonly number[]
  readonly y: readonly number[]
  /** Degrees of freedom ν of the Student-t likelihood. */
  readonly df: number
  /** Noise scale: the Gaussian noise sd and the Student-t scale. */
  readonly noise: number
  readonly ell: number
}

/** The Gaussian-likelihood and Student-t-likelihood posteriors of f on {@link ROBUST_GRID}. */
export interface RobustResult {
  readonly gaussian: LatentSummary
  readonly studentT: LatentSummary
}

/** The latent mean and standard deviation of a fitted variational GP on a grid. */
const latentOf = (fit: Pick<SvgpVerbs, 'latent'>, grid: readonly number[]): LatentSummary => {
  const l = fit.latent(grid.map((v) => [v]))
  return { mean: toFlat(l.mean), sd: toFlat(l.variance).map((v) => Math.sqrt(Math.max(v, 0))) }
}

/**
 * GP regression of y on x under a Gaussian and a Student-t likelihood with the same squared exponential kernel
 * (σ_f = 1, length-scale ℓ) and the same noise scale.
 *
 * @param input - Data, degrees of freedom, noise scale and length-scale.
 * @param progress - Progress callback.
 * @returns The two latent posteriors on the grid.
 */
export function robustFits(input: RobustInput, progress: (fraction: number) => void): RobustResult {
  const kernel = scaleKernel(rbfKernel({ lengthScale: input.ell }), 1)
  const X = input.x.map((v) => [v])
  const y = [...input.y]
  const gauss = gpRegression.with({ kernel, alpha: input.noise ** 2, optimise: false }).fit({ x: X, y })
  const g = gauss.predictWithStd(ROBUST_GRID.map((v) => [v]))
  progress(0.3)
  const robust = svgp
    .with({
      kernel,
      likelihood: { kind: 'studentT', df: input.df, scale: input.noise },
      inducing: X,
      batch: 0,
      optimiseKernel: false,
      optimiseInducing: false,
      optimiseLikelihood: false,
      natural: true,
      // The Student-t likelihood is not log-concave: a natural-gradient step of 0.5 can overshoot (it does for
      // ν = 30 on this data), while 0.2 converges for every ν within 100 steps.
      naturalRate: 0.2,
      maxIter: 100,
      tol: 0,
    })
    .fit({ x: X, y }, { key: key(0) })
  progress(1)
  return { gaussian: { mean: toFlat(g.mean), sd: toFlat(g.std) }, studentT: latentOf(robust, ROBUST_GRID) }
}

/** The true log rate of the count data: f(x) = 1 + sin(x) − 0.1x, so the rate e^f runs from about 0.2 to 7. */
export const trueLogRate = (x: number) => 1 + Math.sin(x) - 0.1 * x

/** The inputs of {@link countFits}. */
export interface CountInput {
  readonly n: number
  readonly seed: number
  readonly ell: number
}

/** The count data and the two fits on {@link COUNT_GRID}. */
export interface CountResult {
  readonly x: number[]
  readonly y: number[]
  /** The Poisson GP's posterior of the log rate f. */
  readonly poisson: LatentSummary
  /** The Gaussian GP on the raw counts (noise variance set to the mean count). */
  readonly gaussian: LatentSummary
  /** The Gaussian GP's noise variance. */
  readonly noiseVariance: number
}

/**
 * n counts at evenly spaced inputs on [0, 10] drawn from Poisson(e^f(x)), fitted by a Poisson GP and by a Gaussian GP.
 *
 * @param input - Number of points, seed and length-scale.
 * @param progress - Progress callback.
 * @returns The data and both posteriors.
 */
export function countFits(input: CountInput, progress: (fraction: number) => void): CountResult {
  const x = toFlat(linspace(0.1, 9.9, input.n))
  const y = Array.from(
    toFlat(
      poissonEach(
        x.map((v) => Math.exp(trueLogRate(v))),
        (i) => foldIn(key(input.seed), i),
      ),
    ),
  )
  const X = x.map((v) => [v])
  const kernel = scaleKernel(rbfKernel({ lengthScale: input.ell }), 1)
  const poisson = svgp
    .with({
      kernel,
      likelihood: { kind: 'poisson' },
      inducing: X,
      batch: 0,
      optimiseKernel: false,
      optimiseInducing: false,
      natural: true,
      naturalRate: 0.5,
      maxIter: 60,
      tol: 0,
    })
    .fit({ x: X, y }, { key: key(0) })
  progress(0.7)
  // The Gaussian GP sees the counts as real numbers: mean removed, noise variance the mean count (Poisson-like).
  const mean = y.reduce((s, v) => s + v, 0) / y.length
  const signal = scaleKernel(rbfKernel({ lengthScale: input.ell }), Math.max(mean, 1))
  const gauss = gpRegression
    .with({ kernel: signal, alpha: Math.max(mean, 0.5), optimise: false })
    .fit({ x: X, y: y.map((v) => v - mean) })
  const g = gauss.predictWithStd(COUNT_GRID.map((v) => [v]))
  progress(1)
  return {
    x,
    y,
    poisson: latentOf(poisson, COUNT_GRID),
    gaussian: { mean: toFlat(g.mean).map((v) => v + mean), sd: toFlat(g.std) },
    noiseVariance: Math.max(mean, 0.5),
  }
}
