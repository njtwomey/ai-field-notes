/**
 * Prior draws from a deep Gaussian process on a one-dimensional grid, for the figure of the deep-GP note: layer 1 is a
 * GP over the inputs, and each later layer is a GP whose inputs are the previous layer's outputs at the same grid
 * points, f_ℓ = g_ℓ(f_{ℓ−1}(x)) with g_ℓ ~ GP(0, k). Every layer has a squared exponential kernel of unit variance,
 * evaluated by omai-engine's `rbfKernel` and factorised by its Cholesky routine. Stands in for a deep-GP sampler the
 * engine does not have (OMAI_ENGINE_GAPS.md, gaussian-processes-1, `deepGpPrior`).
 */

import { rbfKernel } from 'omai-engine/kernels'
import { priorDraws, priorFactor } from './kernels'

/**
 * One draw of every layer of a deep GP prior at the grid.
 *
 * @param grid - Scalar inputs.
 * @param layers - Number of layers L (at least 1).
 * @param ell - Length-scale of every layer's kernel.
 * @param normals - L rows of standard normals, each as long as the grid (one row per layer).
 * @returns The outputs of layers 1, …, L at the grid.
 */
export function deepGpDraw(
  grid: readonly number[],
  layers: number,
  ell: number,
  normals: readonly (readonly number[])[],
): number[][] {
  const kernel = rbfKernel({ lengthScale: ell })
  const outputs: number[][] = []
  let inputs = [...grid]
  for (let layer = 0; layer < layers; layer++) {
    const values = priorDraws(priorFactor(kernel, inputs), [normals[layer]])[0]
    outputs.push(values)
    inputs = values
  }
  return outputs
}

/**
 * The marginal covariance of a two-layer deep GP with squared exponential kernels of unit variance, at distance r:
 * given layer 1, the covariance is exp(−d²/2ℓ₂²) with d = f₁(x) − f₁(x′) ~ N(0, 2(1 − e^{−r²/2ℓ₁²})), and its
 * expectation over d is (1 + s²/ℓ₂²)^{−1/2}.
 *
 * @param r - Distance between the inputs.
 * @param ell1 - Length-scale of layer 1.
 * @param ell2 - Length-scale of layer 2.
 * @returns The covariance (also the correlation, the variance being 1).
 */
export function twoLayerCovariance(r: number, ell1: number, ell2: number): number {
  const s2 = 2 * (1 - Math.exp(-(r * r) / (2 * ell1 * ell1)))
  return 1 / Math.sqrt(1 + s2 / (ell2 * ell2))
}
