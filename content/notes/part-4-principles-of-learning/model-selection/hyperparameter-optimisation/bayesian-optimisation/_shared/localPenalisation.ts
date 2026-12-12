import { ndtr } from 'omai-engine/numerics/special'
import { abs, add, asTensor, div, mul, prod, stack, sub, toFlat } from 'omai-engine/tensor'

/**
 * Local penalisation (González, Dai, Hennig and Lawrence, 2016) of a non-negative acquisition on a one-dimensional
 * grid in the unit interval, for minimisation: each pending point x_j excludes a ball of radius (μ(x_j) − M)/L, softly,
 * by the factor Φ((L |x − x_j| + M − μ(x_j)) / σ(x_j)), with L the largest slope of the posterior mean over the grid
 * and M the smallest of the incumbent and the posterior mean. Composed from tensor arithmetic and the normal cdf.
 */
export function localPenalisation(
  acquisition: readonly number[],
  grid: readonly number[],
  mean: readonly number[],
  sd: readonly number[],
  pending: readonly number[],
  incumbent: number,
): number[] {
  if (pending.length === 0) return [...acquisition]
  // On a sorted line the largest slope over all pairs is the largest between neighbours.
  const slopes = grid.slice(1).map((x, i) => Math.abs(mean[i + 1] - mean[i]) / (x - grid[i]))
  const L = Math.max(...slopes, 1e-7)
  const M = Math.min(incumbent, ...mean)
  const x = asTensor([...grid])
  const factors = pending.map((index) => {
    const top = add(mul(abs(sub(x, grid[index])), L), M - mean[index])
    return ndtr(div(top, Math.max(sd[index], 1e-300)))
  })
  return toFlat(mul(asTensor([...acquisition]), prod(stack(factors, 0), 0)))
}
