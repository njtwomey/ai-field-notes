/**
 * Covariance functions for the figures of the covariance-functions note, built from omai-engine's kernels and kernel
 * algebra (`sumKernel`, `productKernel`, `scaleKernel`), with prior draws through omai's Cholesky factorisation, and
 * the spectral densities of the stationary kernels on the real line.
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
import { lgamma } from 'omai-engine/numerics/special'
import { add, eye, item, matmul, mul, tensor, toArray, transpose, type Value } from 'omai-engine/tensor'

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

/**
 * The spectral density S(s) of a stationary kernel on the real line with unit variance, at frequency s in cycles per
 * unit input, so that k(τ) = ∫ S(s) e^{2πisτ} ds and ∫ S(s) ds = 1 (Rasmussen and Williams, equations 4.15 and 4.20
 * with D = 1). The Matérn density has a power-law tail S(s) ∝ s^{−(2ν+1)}; the squared exponential's (ν = ∞) is
 * Gaussian with standard deviation 1/(2πℓ). Stands in for a spectral density the engine's kernels do not expose
 * (OMAI_ENGINE_GAPS.md, gaussian-processes-1, `spectralDensity`).
 *
 * @param nu - Smoothness ν of the Matérn kernel, or Infinity for the squared exponential.
 * @param ell - Length-scale ℓ.
 * @param s - Frequency.
 * @returns S(s).
 */
export function maternSpectralDensity(nu: number, ell: number, s: number): number {
  if (!Number.isFinite(nu)) return Math.sqrt(2 * Math.PI) * ell * Math.exp(-2 * Math.PI ** 2 * ell ** 2 * s ** 2)
  // log of 2 √π Γ(ν + 1/2) (2ν)^ν / (Γ(ν) ℓ^{2ν}), then times (2ν/ℓ² + 4π²s²)^{−(ν + 1/2)}.
  const logC =
    Math.log(2 * Math.sqrt(Math.PI)) +
    item(lgamma(nu + 0.5)) -
    item(lgamma(nu)) +
    nu * Math.log(2 * nu) -
    2 * nu * Math.log(ell)
  return Math.exp(logC - (nu + 0.5) * Math.log((2 * nu) / ell ** 2 + 4 * Math.PI ** 2 * s ** 2))
}

/** One component of a spectral mixture on the real line: weight w, mean frequency μ and spectral scale σ. */
export interface SpectralComponent {
  readonly weight: number
  readonly mean: number
  readonly scale: number
}

/**
 * The spectral density of a one-dimensional spectral mixture kernel, a sum over components of
 * (w/2)[N(s; μ, σ²) + N(s; −μ, σ²)], symmetric in s, whose Fourier transform is omai's `spectralMixtureKernel`.
 *
 * @param components - The components.
 * @param s - Frequency.
 * @returns S(s).
 */
export function spectralMixtureDensity(components: readonly SpectralComponent[], s: number): number {
  const normal = (x: number, m: number, sd: number) =>
    Math.exp(-0.5 * ((x - m) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI))
  return components.reduce(
    (acc, c) => acc + (c.weight / 2) * (normal(s, c.mean, c.scale) + normal(s, -c.mean, c.scale)),
    0,
  )
}
