/**
 * Binary GP classification in one dimension under the Laplace approximation, for the figure of the classification
 * note, on omai-engine's `gpClassifier` with the hyperparameters held fixed: the mode of p(f | y) by Newton's method
 * (Rasmussen and Williams, algorithm 3.1), the latent predictive mean and variance (algorithm 3.2) and the predictive
 * probability averaged over the latent posterior by Gauss–Hermite quadrature. Squared exponential kernel with signal
 * sd σ_f and length-scale ℓ, logistic likelihood.
 */

import { gpClassifier } from 'omai-engine/gp'
import { rbfKernel, scaleKernel } from 'omai-engine/kernels'
import { toFlat } from 'omai-engine/tensor'

export type LaplaceFit = {
  /** Latent posterior mean and standard deviation at the grid. */
  mean: number[]
  sd: number[]
  /** p(y = 1 | x) averaged over the latent posterior at the grid. */
  averaged: number[]
  /** Newton iterations to convergence. */
  iterations: number
}

/**
 * The Laplace posterior of a GP classifier on inputs x with labels t (0 or 1, both present), evaluated at the grid.
 *
 * @param x - Training inputs.
 * @param t - Labels, 0 or 1.
 * @param ell - Length-scale ℓ.
 * @param sf - Signal sd σ_f.
 * @param grid - Test inputs.
 * @returns The latent mean and sd, the averaged probability and the iteration count.
 */
export function laplaceClassifier(x: number[], t: number[], ell: number, sf: number, grid: number[]): LaplaceFit {
  const fitted = gpClassifier
    .with({
      kernel: scaleKernel(rbfKernel({ lengthScale: ell }), sf * sf),
      method: 'laplace',
      likelihood: 'logit',
      optimise: false,
      predictive: 'quadrature',
    })
    .fit({ x: x.map((v) => [v]), y: t })
  const G = grid.map((v) => [v])
  const latent = fitted.latent(G)
  // predictProba is [m, 2] with the columns in the order of the classes 0 and 1.
  const proba = toFlat(fitted.predictProba(G))
  // The fit runs one Newton iteration per step, so the run's step count is the iteration count.
  let iterations = NaN
  for (const e of fitted.run.events) if (e.type === 'end') iterations = e.steps
  return {
    mean: toFlat(latent.mean),
    sd: toFlat(latent.variance).map((v) => Math.sqrt(Math.max(v, 0))),
    averaged: grid.map((_, j) => proba[2 * j + 1]),
    iterations,
  }
}
