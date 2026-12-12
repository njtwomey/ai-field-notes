import { kde as engineKde } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

export type Kernel = 'gaussian' | 'epanechnikov' | 'tophat'

export const KERNEL_OPTIONS = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'epanechnikov', label: 'Epanechnikov' },
  { value: 'tophat', label: 'box' },
] as const satisfies readonly { value: Kernel; label: string }[]

/** The radius of each kernel scaled to unit variance: the Epanechnikov kernel on [−√5, √5], the box on [−√3, √3]. */
const UNIT_VARIANCE_RADIUS: Record<Kernel, number> = { gaussian: 1, epanechnikov: Math.sqrt(5), tophat: Math.sqrt(3) }

/**
 * f̂(x) = (1/nh) Σ K((x − xᵢ)/h) on each grid point (engine `kde`), with every kernel scaled to unit variance so that
 * one bandwidth h means the same spread as the Gaussian's.
 */
export function kde(data: number[], grid: number[], h: number, kind: Kernel): number[] {
  const fit = engineKde(
    data.map((v) => [v]),
    { bandwidth: h * UNIT_VARIANCE_RADIUS[kind], kernel: kind },
  )
  return Array.from(toFlat(fit.evaluate(grid.map((v) => [v]))))
}
