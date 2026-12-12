/**
 * The maximum-entropy policy of one state with action values Q: π_α(a) ∝ exp(Q(a)/α), its soft value α log Σ exp(Q/α)
 * and its entropy, from omai's softmax, logsumexp and entropy; and the temperature whose soft policy has a given
 * entropy (the fixed point of soft actor-critic's temperature tuning), by omai's `brentq` on log α.
 */
import { entropy } from 'omai-engine/information'
import { brentq } from 'omai-engine/numerics/roots'
import { item, logsumexp, softmax, tensor, toFlat } from 'omai-engine/tensor'

/** π_α = softmax(Q / α). */
export const softPolicy = (q: readonly number[], alpha: number): number[] =>
  toFlat(softmax(tensor(q.map((v) => v / alpha))))

/** The soft value V = α log Σ_a exp(Q(a)/α) = E_π[Q] + α H(π) at the soft policy. */
export const softValue = (q: readonly number[], alpha: number) =>
  alpha * item(logsumexp(tensor(q.map((v) => v / alpha))))

/** The entropy of a probability vector, in nats. */
export const policyEntropy = (p: readonly number[]) => item(entropy([...p]))

/** Temperatures searched: 10⁻³ to 10³. */
const LOG_LO = Math.log(1e-3)
const LOG_HI = Math.log(1e3)

/**
 * The temperature α at which the soft policy's entropy equals `target` (entropy rises from near 0 to log |A| as α
 * grows), or the nearest end of the searched range when the target lies outside what the range reaches.
 */
export function temperatureFor(q: readonly number[], target: number): number {
  const gap = (logAlpha: number) => policyEntropy(softPolicy(q, Math.exp(logAlpha))) - target
  const lo = gap(LOG_LO)
  const hi = gap(LOG_HI)
  if (lo >= 0) return Math.exp(LOG_LO)
  if (hi <= 0) return Math.exp(LOG_HI)
  return Math.exp(brentq(gap, LOG_LO, LOG_HI).root)
}
