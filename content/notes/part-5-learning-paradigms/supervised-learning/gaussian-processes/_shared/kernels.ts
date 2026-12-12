/**
 * Covariance functions for the figures of the covariance-functions note, built from omai-engine's kernels and kernel
 * algebra (`sumKernel`, `productKernel`, `scaleKernel`), with prior draws through omai's Cholesky factorisation. The
 * spectral densities are omai's (`maternSpectralDensity`, `spectralMixtureDensity`).
 */

import {
  linearKernel,
  maternKernel,
  periodicKernel,
  productKernel,
  rationalQuadraticKernel,
  rbfKernel,
  scaleKernel,
  sumKernel,
  type Kernel,
} from 'omai-engine/kernels'
import { cholesky } from 'omai-engine/numerics/linalg'
import { add, eye, matmul, mul, tensor, toArray, transpose, type Value } from 'omai-engine/tensor'

/** The kernels of the prior-samples figure. */
export type PriorKernelName =
  'se' | 'matern12' | 'matern32' | 'matern52' | 'rq' | 'periodic' | 'linear' | 'se-x-periodic' | 'se-plus-linear'

/**
 * A kernel of the prior-samples figure at length-scale ℓ, with σ_f = 1 unless stated: the rational quadratic has
 * α = 0.5, the periodic kernel period 2, the linear kernel variance 0.09 (σ_v = 0.3, no offset). The product
 * multiplies a squared exponential of length-scale 3ℓ by a periodic kernel (ℓ = 1, period 2), so the repeating shape
 * drifts; the sum adds a linear kernel to a squared exponential of variance 0.49.
 *
 * @param name - The kernel.
 * @param ell - Length-scale ℓ.
 * @returns The omai kernel.
 */
export function priorKernel(name: PriorKernelName, ell: number): Kernel {
  switch (name) {
    case 'se':
      return rbfKernel({ lengthScale: ell })
    case 'matern12':
      return maternKernel({ nu: 0.5, lengthScale: ell })
    case 'matern32':
      return maternKernel({ nu: 1.5, lengthScale: ell })
    case 'matern52':
      return maternKernel({ nu: 2.5, lengthScale: ell })
    case 'rq':
      return rationalQuadraticKernel({ alpha: 0.5, lengthScale: ell })
    case 'periodic':
      return periodicKernel({ lengthScale: ell, period: 2 })
    case 'linear':
      return linearKernel({ variance: 0.09 })
    case 'se-x-periodic':
      return productKernel(rbfKernel({ lengthScale: 3 * ell }), periodicKernel({ lengthScale: 1, period: 2 }))
    case 'se-plus-linear':
      return sumKernel(scaleKernel(rbfKernel({ lengthScale: ell }), 0.49), linearKernel({ variance: 0.09 }))
  }
}

/**
 * The lower Cholesky factor of a kernel's Gram matrix on a grid of scalar inputs, with jitter 1e-6 on the diagonal.
 *
 * @param kernel - The kernel.
 * @param grid - Scalar inputs.
 * @returns L with L Lᵀ = K + 10⁻⁶ I.
 */
export function priorFactor(kernel: Kernel, grid: readonly number[]): Value {
  return cholesky(add(kernel.k(grid.map((x) => [x])), mul(eye(grid.length), 1e-6)))
}

/**
 * Zero-mean prior draws L z, one per row of standard normals.
 *
 * @param factor - The Cholesky factor from {@link priorFactor}.
 * @param normals - Rows of standard normals, each as long as the grid.
 * @returns One draw per row.
 */
export function priorDraws(factor: Value, normals: readonly (readonly number[])[]): number[][] {
  if (normals.length === 0) return []
  return toArray(matmul(tensor(normals.map((z) => [...z])), transpose(factor))) as number[][]
}

/** One component of a spectral mixture on the real line: weight w, mean frequency μ and spectral scale σ. */
export interface SpectralComponent {
  readonly weight: number
  readonly mean: number
  readonly scale: number
}
