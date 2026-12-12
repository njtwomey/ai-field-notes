/**
 * Domain sampling weights for a pretraining mixture, for the curricula-and-data-mixtures note: proportional sampling,
 * temperature sampling (a softmax of log sizes, computed with the engine's `softmax`) and UniMax (Chung et al., 2023),
 * with the number of epochs each weighting spends on each domain for a token budget.
 *
 * `temperatureWeights` and `unimaxWeights` stand in for missing engine methods; see OMAI_ENGINE_GAPS.md, section
 * curricula-and-mixtures-1.
 */
import { softmax, toFlat } from 'omai-engine/tensor'

/**
 * Temperature sampling: weight αₖ ∝ Uₖ^(1/T) for a domain of Uₖ unique tokens, which is softmax(log Uₖ / T).
 * T = 1 samples in proportion to size; T → ∞ samples uniformly.
 *
 * @param sizes - Unique tokens per domain (positive).
 * @param temperature - T ≥ 1.
 * @returns The sampling weights, summing to one.
 */
export function temperatureWeights(sizes: readonly number[], temperature: number): number[] {
  return toFlat(softmax(sizes.map((u) => Math.log(u) / temperature)))
}

/**
 * UniMax sampling (Chung et al., 2023): spread a token budget over the domains as evenly as possible without taking
 * more than `maxEpochs` passes over any domain. Domains are visited from smallest to largest; each takes the even
 * share of the budget left, or `maxEpochs` passes over itself if that is smaller.
 *
 * @param sizes - Unique tokens per domain (positive).
 * @param budget - Training tokens to spend, in the units of `sizes`.
 * @param maxEpochs - The cap N on passes over a domain.
 * @returns The sampling weights, summing to one.
 */
export function unimaxWeights(sizes: readonly number[], budget: number, maxEpochs: number): number[] {
  const order = sizes.map((_, k) => k).sort((a, b) => (sizes[a] ?? 0) - (sizes[b] ?? 0))
  const allocated: number[] = sizes.map(() => 0)
  let remaining = budget
  order.forEach((k, i) => {
    const even = remaining / (order.length - i)
    const cap = (sizes[k] ?? 0) * maxEpochs
    allocated[k] = Math.min(even, cap)
    remaining -= allocated[k] ?? 0
  })
  const total = allocated.reduce((a, b) => a + b, 0)
  return allocated.map((a) => (total > 0 ? a / total : 0))
}

/** Passes over each domain when a budget of tokens is drawn with the given weights: αₖ D / Uₖ. */
export function epochsPerDomain(weights: readonly number[], sizes: readonly number[], budget: number): number[] {
  return weights.map((a, k) => (a * budget) / (sizes[k] ?? 1))
}
