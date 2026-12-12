/**
 * One-dimensional kernels shared by the reproducing-kernel-hilbert-space and representer-theorem figures: the engine's
 * exponential and RBF kernels, and the Brownian motion kernel min(x, x′), which the engine lacks.
 */
import { defineKernel, exponentialKernel, type Kernel, rbfKernel } from 'omai-engine/kernels'
import { minimum, reshape, swapaxes } from 'omai-engine/tensor'

/**
 * The Brownian motion (Wiener) kernel k(x, x′) = min(x, x′) on [0, ∞), the covariance of standard Brownian motion.
 * Its RKHS holds the functions with f(0) = 0 and ‖f‖² = ∫ f′². Points are rows `[n, 1]`.
 *
 * Stands in for a missing engine kernel (OMAI_ENGINE_GAPS.md, kernel-methods-2: `brownianKernel`).
 */
export const brownianKernel = (): Kernel =>
  defineKernel({
    name: 'brownian',
    params: {},
    matrix: (_p, x, y) => minimum(x, swapaxes(y ?? x, 0, 1)),
    diag: (_p, x) => reshape(x, [-1]),
  })

/** The kernels the one-dimensional figures offer. */
export type KernelName = 'brownian' | 'exponential' | 'rbf'

export const KERNEL_OPTIONS: { value: KernelName; label: string }[] = [
  { value: 'brownian', label: 'min(x, x′)' },
  { value: 'exponential', label: 'exp(−|x − x′| / ℓ)' },
  { value: 'rbf', label: 'exp(−(x − x′)² / 2ℓ²)' },
]

/** The engine kernel of a name; the length-scale ℓ is ignored by min(x, x′). */
export function kernelByName(name: KernelName, lengthScale: number): Kernel {
  if (name === 'brownian') return brownianKernel()
  if (name === 'exponential') return exponentialKernel({ lengthScale })
  return rbfKernel({ lengthScale })
}

/** Points on a line as the rows `[n, 1]` that kernels take. */
export const rows = (xs: readonly number[]): number[][] => xs.map((v) => [v])
