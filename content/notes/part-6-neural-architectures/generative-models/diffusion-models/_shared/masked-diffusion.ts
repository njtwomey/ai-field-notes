/**
 * Absorbing-state (masked) diffusion on a short token sequence, for the discrete-diffusion figure. The mask schedule is
 * the engine's `maskingSchedule`. The sampler is figure-specific: the engine's `unmaskSampler` counts reveals with
 * ⌈L m⌉ and orders by the model's probability of the token it draws, while this one rounds L m and orders by a planted
 * confidence of an oracle that always draws the right token.
 *
 * The mask schedule m(t) is the probability that a token is masked at time t ∈ [0, 1] (m(0) = 0, m(1) = 1). The
 * sampler runs K steps from t = 1 to t = 0; between t and s < t the expected number of tokens revealed is
 * L (m(t) − m(s)). This module reveals exactly that many (rounded so the total is L), chosen at random or by a
 * planted confidence. The "model" is an oracle that always predicts the true token: the figure is about which
 * tokens are revealed when, not about predicting them.
 */
import { foldIn, keyFromPath, permutation, uniform } from 'omai-engine/random'
import { maskingSchedule } from 'omai-engine/stochastic'
import { toFlat } from 'omai-engine/tensor'

export type MaskSchedule = 'linear' | 'cosine'
export type RevealOrder = 'random' | 'confidence'

/**
 * The mask probability m(t): linear m = t, or the cosine schedule of MaskGIT, m = sin(π t / 2), which keeps most
 * tokens masked through the early (noisy) steps and reveals many at the end (`maskingSchedule`).
 *
 * @param schedule - The schedule.
 * @param t - The time in [0, 1].
 * @returns The probability that a token is masked.
 */
export function maskRate(schedule: MaskSchedule, t: number): number {
  return maskingSchedule(schedule).rate(Math.min(1, Math.max(0, t)))
}

/**
 * How many tokens each of K steps reveals: the differences of the rounded masked counts L m(t_k), so they sum to L.
 * When K ≤ L every step reveals at least one token, as in MaskGIT.
 *
 * @param schedule - The schedule.
 * @param length - The sequence length L.
 * @param steps - The number of steps K.
 * @returns K counts.
 */
export function revealCounts(schedule: MaskSchedule, length: number, steps: number): number[] {
  const masked = [length]
  for (let k = 1; k <= steps; k++) {
    const target = Math.round(length * maskRate(schedule, 1 - k / steps))
    const previous = masked[k - 1] ?? 0
    const floor = steps <= length ? steps - k : 0
    masked.push(steps <= length ? Math.max(floor, Math.min(previous - 1, target)) : Math.min(previous, target))
  }
  return masked.slice(1).map((m, k) => (masked[k] ?? 0) - m)
}

/** One run of the sampler: the step at which each position is revealed (1-based), and the masked count per step. */
export interface UnmaskTrace {
  readonly revealedAt: number[]
  readonly masked: number[]
}

/**
 * The parallel unmasking sampler.
 *
 * @param length - The sequence length.
 * @param options - Schedule, steps, reveal order, the planted confidence per position (for 'confidence') and the
 *   seed.
 * @returns The trace.
 */
export function unmaskTrace(
  length: number,
  options: {
    readonly schedule: MaskSchedule
    readonly steps: number
    readonly order: RevealOrder
    readonly confidence: (position: number, revealed: readonly boolean[]) => number
    readonly seed: number
  },
): UnmaskTrace {
  const counts = revealCounts(options.schedule, length, options.steps)
  const revealedAt = new Array<number>(length).fill(0)
  const open = new Array<boolean>(length).fill(false)
  const root = keyFromPath(options.seed, 'unmasking')
  const masked = [length]
  counts.forEach((count, k) => {
    const candidates = revealedAt.map((r, i) => (r === 0 ? i : -1)).filter((i) => i >= 0)
    let chosen: number[]
    if (options.order === 'random') {
      const perm = Array.from(toFlat(permutation(foldIn(root, k), candidates.length)))
      chosen = perm.slice(0, count).map((j) => candidates[j] ?? 0)
    } else {
      // Ties in the planted confidence are broken by a small seeded jitter.
      const jitter = toFlat(uniform(foldIn(root, 1000 + k), [length]))
      chosen = [...candidates]
        .sort(
          (a, b) =>
            options.confidence(b, open) +
            1e-3 * (jitter[b] ?? 0) -
            options.confidence(a, open) -
            1e-3 * (jitter[a] ?? 0),
        )
        .slice(0, count)
    }
    for (const i of chosen) revealedAt[i] = k + 1
    for (const i of chosen) open[i] = true
    masked.push((masked[masked.length - 1] ?? 0) - chosen.length)
  })
  return { revealedAt, masked }
}
