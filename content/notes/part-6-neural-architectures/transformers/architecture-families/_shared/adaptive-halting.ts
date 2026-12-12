/**
 * Adaptive computation time (Graves, 2016) for a fixed table of halting probabilities, for the figure of the note on
 * looped and universal transformers. It stands in for a missing omai-engine function (`adaptiveHalting`, see
 * OMAI_ENGINE_GAPS.md): in a trained model the halting probability of position $i$ at step $n$ is
 * $h_i^n = \sigma(\wvec_h \cdot \svec_i^n + b_h)$, read from its state; here the table is given.
 */

/** The halting of every position: steps taken, remainders, the weight of each step and the ponder cost. */
export interface Halting {
  /** $N_i$: the steps position $i$ takes (1 to maxSteps). */
  readonly steps: number[]
  /** $R_i = 1 - \sum_{n < N_i} h_i^n$: the weight left for the last step. */
  readonly remainders: number[]
  /** $p_i^n$ for $n = 1, \dots,$ maxSteps: $h_i^n$ before the last step, $R_i$ at it, 0 after. Each row sums to 1. */
  readonly weights: number[][]
  /** $\rho_i = N_i + R_i$, the ponder cost of position $i$. */
  readonly ponder: number[]
}

/**
 * Halt each position at the first step where its summed halting probabilities reach $1 - \varepsilon$, or at
 * `maxSteps`; the last step takes the remainder, so the weights of every position sum to 1.
 *
 * @param h - `h[i][n]`: the halting probability of position i at step n + 1, in [0, 1].
 * @param epsilon - The tolerance $\varepsilon$ (0.01 in Graves, 2016), so that one step suffices when $h_i^1 \ge 1 - \varepsilon$.
 * @param maxSteps - The most steps any position may take.
 */
export function adaptiveHalting(h: readonly (readonly number[])[], epsilon: number, maxSteps: number): Halting {
  const steps: number[] = []
  const remainders: number[] = []
  const weights: number[][] = []
  const ponder: number[] = []
  for (const row of h) {
    let total = 0
    let n = 1
    for (; n <= maxSteps; n++) {
      const next = total + (row[n - 1] ?? 0)
      if (next >= 1 - epsilon || n === maxSteps) break
      total = next
    }
    const remainder = 1 - total
    steps.push(n)
    remainders.push(remainder)
    weights.push(Array.from({ length: maxSteps }, (_, k) => (k + 1 < n ? (row[k] ?? 0) : k + 1 === n ? remainder : 0)))
    ponder.push(n + remainder)
  }
  return { steps, remainders, weights, ponder }
}
