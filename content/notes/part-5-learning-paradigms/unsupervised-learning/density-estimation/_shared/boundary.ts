/**
 * Boundary corrections of a Gaussian kernel density estimate for data on [0, ∞), from the engine's `gaussianKde`
 * boundary option: no correction, reflection and renormalisation, on a seeded exponential sample.
 */
import { exponential } from 'omai-engine/dists'
import { keyFromPath } from 'omai-engine/random'
import { gaussianKde, std } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

export const BOUNDARY_METHODS = ['none', 'reflection', 'renormalisation'] as const
export type BoundaryMethod = (typeof BOUNDARY_METHODS)[number]

/** The rate-1 exponential distribution, whose density e^(−x) is 1 at the boundary and has slope −1 there. */
export const EXPONENTIAL = exponential(1)

/** A seeded sample of n draws from the exponential distribution. */
export function exponentialSample(n: number, seed: number): number[] {
  return Array.from(toFlat(EXPONENTIAL.sample(keyFromPath(0, seed), [n])))
}

/** The estimate with bandwidth h at each grid point, under each boundary method. */
export function boundaryEstimates(data: number[], h: number, grid: number[]): Record<BoundaryMethod, number[]> {
  const factor = h / std(data, { ddof: 1 })
  const at = (method: BoundaryMethod) => {
    const fit =
      method === 'none'
        ? gaussianKde(data, { bandwidth: factor })
        : gaussianKde(data, { bandwidth: factor, boundary: { lower: 0, method } })
    return Array.from(toFlat(fit.evaluate(grid)))
  }
  return { none: at('none'), reflection: at('reflection'), renormalisation: at('renormalisation') }
}
