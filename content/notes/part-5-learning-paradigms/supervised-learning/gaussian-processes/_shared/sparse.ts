/**
 * Sparse GP regression in one dimension through given inducing inputs, for the figure of the sparse-GP note, on
 * omai-engine's sparse approximations (squared exponential kernel, σ_f = 1, hyperparameters and inducing inputs held
 * fixed): the predictive mean and sd, the VFE bound, the approximate log marginal likelihood of the chosen method and
 * the trace term that separates the bound from the DTC likelihood.
 */

import { sparseBound, sparseGp } from 'omai-engine/gp'
import { rbfKernel } from 'omai-engine/kernels'
import { toFlat } from 'omai-engine/tensor'

/** VFE (Titsias), FITC or SoR. */
export type SparseMethod = 'vfe' | 'fitc' | 'sor'

export type SparseFit = {
  /** Predictive mean and sd of f at the grid. */
  mean: number[]
  sd: number[]
  /** log N(y | 0, Q + Λ) of the method (for VFE, the DTC value, without the trace term). */
  approx: number
  /** The VFE lower bound on the exact log marginal likelihood. */
  bound: number
  /** The trace term tr(K − Q)/2σ². */
  traceTerm: number
  /** The predictive mean at the inducing inputs: the heights of the inducing variables u = f(z). */
  zMean: number[]
}

/**
 * A sparse GP through inducing inputs z.
 *
 * @param method - The approximation.
 * @param x - Training inputs.
 * @param y - Targets.
 * @param z - Inducing inputs.
 * @param ell - Length-scale ℓ.
 * @param noiseVar - Noise variance σ².
 * @param grid - Test inputs.
 * @returns The fit.
 */
export function sparseFit(
  method: SparseMethod,
  x: readonly number[],
  y: readonly number[],
  z: readonly number[],
  ell: number,
  noiseVar: number,
  grid: readonly number[],
): SparseFit {
  const kernel = rbfKernel({ lengthScale: ell })
  const X = x.map((v) => [v])
  const Z = z.map((v) => [v])
  const bound = sparseBound('vfe', kernel, X, [...y], Z, noiseVar)
  const dtc = sparseBound('dtc', kernel, X, [...y], Z, noiseVar)
  const approx = method === 'vfe' ? dtc : sparseBound(method, kernel, X, [...y], Z, noiseVar)
  const fitted = sparseGp
    .with({ kernel, approximation: method, inducing: Z, noise: noiseVar, optimise: false, normalizeY: false })
    .fit({ x: X, y: [...y] })
  const p = fitted.predictWithStd(grid.map((v) => [v]))
  return {
    mean: toFlat(p.mean),
    sd: toFlat(p.std),
    approx,
    bound,
    traceTerm: dtc - bound,
    zMean: toFlat(fitted.predict(Z)),
  }
}
