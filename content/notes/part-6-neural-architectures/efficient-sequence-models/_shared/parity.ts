/**
 * How well a one-state, input-dependent linear recurrence tracks parity when its state is stored with finite precision
 * (Grazzi et al., 2024, Theorem 1; Sarrof, Veitsman and Hahn, 2024, Theorem 2). The recurrence is h_0 = 1 and
 * h_t = a(x_t) h_{t−1} with a(0) = 1 and a(1) = λ; the state is truncated toward zero to a grid of spacing 2^(−b) at
 * every step, so h depends only on the count of ones c. Exact sums over the Binomial(T, 1/2) counts; plain arithmetic
 * with no engine counterpart (OMAI_ENGINE_GAPS NF-4).
 */

/** Truncate toward zero to the grid of spacing 2^(−b) (−0 is returned as 0). */
export function roundToGrid(x: number, bits: number): number {
  const n = Math.trunc(x * 2 ** bits)
  return n === 0 ? 0 : n / 2 ** bits
}

/** The rounded states h_1 … h_T of the recurrence over `bits`, from h_0 = 1. */
export function parityStates(bits: readonly number[], lambda: number, precision: number): number[] {
  const out: number[] = []
  let h = 1
  for (const x of bits) {
    if (x === 1) h = roundToGrid(lambda * h, precision)
    out.push(h)
  }
  return out
}

/** The rounded state after c ones, for c = 0 … maxCount. */
export function stateValues(lambda: number, precision: number, maxCount: number): number[] {
  const values: number[] = [1]
  for (let c = 1; c <= maxCount; c++) values.push(roundToGrid(lambda * values[c - 1], precision))
  return values
}

/** The number of ones after which the rounded state is 0, or Infinity if it never is within `maxCount` ones. */
export function onesUntilZero(lambda: number, precision: number, maxCount = 1 << 16): number {
  let h = 1
  for (let c = 1; c <= maxCount; c++) {
    h = roundToGrid(lambda * h, precision)
    if (h === 0) return c
  }
  return Infinity
}

/** How parity is read from the final state: one `threshold` on it, or `any` function of it. */
export type ParityReadout = 'threshold' | 'any'

/**
 * The best parity accuracy over all strings of each length T = 1 … maxLength (uniform bits), read by one threshold on
 * the final state or by any function of it, and the stored state after each count of ones. O(maxLength²).
 */
export function parityAccuracyByLength(options: {
  lambda: number
  precision: number
  maxLength: number
  readout: ParityReadout
}): { accuracy: number[]; values: number[] } {
  const { lambda, precision, maxLength, readout } = options
  const values = stateValues(lambda, precision, maxLength)
  const accuracy: number[] = []
  for (let T = 1; T <= maxLength; T++) {
    // Binomial(T, 1/2) probabilities of c ones, by the ratio recurrence.
    const p: number[] = [2 ** -T]
    for (let c = 0; c < T; c++) p.push((p[c] * (T - c)) / (c + 1))
    // Probability mass of even and odd counts at each distinct stored value.
    const groups = new Map<number, [number, number]>()
    for (let c = 0; c <= T; c++) {
      const v = values[c] === 0 ? 0 : values[c] // −0 and +0 are one stored value
      const g = groups.get(v) ?? [0, 0]
      g[c % 2] += p[c]
      groups.set(v, g)
    }
    if (readout === 'any') {
      let acc = 0
      for (const [even, odd] of groups.values()) acc += Math.max(even, odd)
      accuracy.push(acc)
    } else {
      const sorted = [...groups.entries()].sort((a, b) => a[0] - b[0]).map((e) => e[1])
      const totalEven = sorted.reduce((a, g) => a + g[0], 0)
      const totalOdd = sorted.reduce((a, g) => a + g[1], 0)
      let best = Math.max(totalEven, totalOdd)
      let belowEven = 0
      let belowOdd = 0
      for (let k = 0; k < sorted.length - 1; k++) {
        belowEven += sorted[k][0]
        belowOdd += sorted[k][1]
        // Even below the threshold and odd above it, or the other way round.
        best = Math.max(best, belowEven + (totalOdd - belowOdd), belowOdd + (totalEven - belowEven))
      }
      accuracy.push(best)
    }
  }
  return { accuracy, values }
}
