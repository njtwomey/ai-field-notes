/**
 * The three Gaussian approximations of binary GP classification side by side, for the comparison figure of the
 * classification note: the Laplace approximation and expectation propagation from omai-engine's `gpClassifier`, and
 * the variational Gaussian approximation from its `svgp` with the inducing inputs placed on the training inputs and
 * held there (the full variational GP, fitted by natural-gradient steps). All three use the probit likelihood
 * p(y = 1 | f) = Φ(f) and the same squared exponential kernel with signal sd σ_f and length-scale ℓ, held fixed.
 */

import { gpClassifier, svgp } from 'omai-engine/gp'
import { rbfKernel, scaleKernel } from 'omai-engine/kernels'
import { ndtr } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, tensor, toFlat } from 'omai-engine/tensor'

export type Approximation = 'laplace' | 'ep' | 'vi'

export type ApproximateFit = {
  /** Latent posterior mean and standard deviation at the grid. */
  mean: number[]
  sd: number[]
  /** p(y = 1 | x) = Φ(μ / √(1 + s²)) at the grid, exact for the probit likelihood given the Gaussian approximation. */
  probability: number[]
  /** The approximate log marginal likelihood (Laplace, EP) or the evidence lower bound (variational). */
  evidence: number
}

/** The class-1 probability of the data generator: Φ(2 sin(0.8 x)). */
export const trueProbability = (x: number) => item(ndtr(2 * Math.sin(0.8 * x)))

/**
 * n labelled inputs, uniform on [−5, 5], with labels drawn from {@link trueProbability}.
 *
 * @param n - Number of points.
 * @param seed - The data seed.
 * @returns Inputs and 0/1 labels.
 */
export function classificationData(n: number, seed: number): { x: number[]; t: number[] } {
  const g = new Generator(keyFromPath(7, seed, n))
  const x = toFlat(g.uniform([n], -5, 5))
  const u = toFlat(g.uniform([n]))
  return { x, t: x.map((v, i) => (u[i] < trueProbability(v) ? 1 : 0)) }
}

/**
 * The Laplace, EP and variational posteriors of a probit GP classifier on inputs x with labels t (both classes present).
 *
 * @param x - Training inputs.
 * @param t - Labels, 0 or 1.
 * @param ell - Length-scale ℓ.
 * @param sf - Signal sd σ_f.
 * @param grid - Test inputs.
 * @returns The three fits.
 */
export function compareApproximations(
  x: number[],
  t: number[],
  ell: number,
  sf: number,
  grid: number[],
): Record<Approximation, ApproximateFit> {
  const kernel = scaleKernel(rbfKernel({ lengthScale: ell }), sf * sf)
  const X = x.map((v) => [v])
  const G = grid.map((v) => [v])
  const summarise = (mean: number[], variance: number[], evidence: number): ApproximateFit => ({
    mean,
    sd: variance.map((v) => Math.sqrt(Math.max(v, 0))),
    probability: toFlat(ndtr(tensor(mean.map((m, j) => m / Math.sqrt(1 + Math.max(variance[j], 0)))))),
    evidence,
  })
  const classical = (method: 'laplace' | 'ep') => {
    const fitted = gpClassifier.with({ kernel, method, likelihood: 'probit', optimise: false }).fit({ x: X, y: t })
    const latent = fitted.latent(G)
    return summarise(toFlat(latent.mean), toFlat(latent.variance), fitted.params.logMarginalLikelihood)
  }
  const variational = svgp
    .with({
      kernel,
      likelihood: { kind: 'bernoulli', link: 'probit' },
      inducing: X,
      batch: 0,
      optimiseKernel: false,
      optimiseInducing: false,
      natural: true,
      naturalRate: 0.5,
      maxIter: 40,
      tol: 0,
    })
    .fit({ x: X, y: t }, { key: keyFromPath(0) })
  const latent = variational.latent(G)
  return {
    laplace: classical('laplace'),
    ep: classical('ep'),
    vi: summarise(toFlat(latent.mean), toFlat(latent.variance), variational.params.elbo),
  }
}
