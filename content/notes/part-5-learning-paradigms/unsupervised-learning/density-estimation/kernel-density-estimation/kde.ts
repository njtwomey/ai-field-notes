import { gaussianKde, std } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

export type Kernel = 'gaussian' | 'epanechnikov' | 'tophat'

export const KERNEL_OPTIONS = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'epanechnikov', label: 'Epanechnikov' },
  { value: 'tophat', label: 'box' },
] as const satisfies readonly { value: Kernel; label: string }[]

/**
 * The Epanechnikov and box kernels scaled to unit variance, so that one bandwidth h means the same spread as the
 * Gaussian's: the Epanechnikov kernel on [−√5, √5] and the box on [−√3, √3]. The engine's `gaussianKde` has only the
 * Gaussian kernel; these stand in for a kernel option (OMAI_ENGINE_GAPS.md, clustering-5 and density-estimation-1).
 */
function compactKernel(kind: Exclude<Kernel, 'gaussian'>, u: number): number {
  if (kind === 'epanechnikov') return Math.abs(u) < Math.sqrt(5) ? (3 / (4 * Math.sqrt(5))) * (1 - (u * u) / 5) : 0
  return Math.abs(u) < Math.sqrt(3) ? 1 / (2 * Math.sqrt(3)) : 0
}

/**
 * f̂(x) = (1/nh) Σ K((x − xᵢ)/h) on each grid point: the engine's Gaussian kernel density estimate (its bandwidth
 * factor is h over the sample standard deviation), or a compact kernel summed directly.
 */
export function kde(data: number[], grid: number[], h: number, kind: Kernel): number[] {
  if (kind === 'gaussian') {
    return Array.from(toFlat(gaussianKde(data, { bandwidth: h / std(data, { ddof: 1 }) }).evaluate(grid)))
  }
  return grid.map((x) => data.reduce((s, xi) => s + compactKernel(kind, (x - xi) / h), 0) / (data.length * h))
}
