/**
 * The logit-scale study of the note on QK normalisation and logit soft-capping, composed from omai-engine calls: 64
 * queries and 64 keys of width 16 drawn from a standard normal, scaled by a common factor σ (as growing query and key
 * weights would scale them), and attended with omai-engine's `attention`: plainly (logits σ² q·k / √d), with the logits
 * soft-capped at c (`softCap`), or after RMS normalisation of each query and key (`rmsNorm`) with a fixed gain g, which
 * removes σ. The readout is the mean entropy of the attention rows (`entropy`) and one query's weights sorted.
 */
import { entropy } from 'omai-engine/information'
import { attention, rmsNorm } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { mean, mul, type Value, toFlat, zeros } from 'omai-engine/tensor'

/** Queries and keys per draw, and their width d. */
export const KEYS = 64
export const WIDTH = 16

/** How the logits are formed. */
export type LogitVariant = 'plain' | 'capped' | 'normed'

/** A seeded draw of queries and keys, `[KEYS, WIDTH]` each. */
export function draw(seed: number): { q: Value; k: Value } {
  return {
    q: new Generator(keyFromPath(seed, 0)).normal([KEYS, WIDTH]),
    k: new Generator(keyFromPath(seed, 1)).normal([KEYS, WIDTH]),
  }
}

/** The attention weights `[KEYS, KEYS]` of one variant at weight scale σ, soft cap c and normalisation gain g. */
export function weightsAt(
  qk: { q: Value; k: Value },
  sigma: number,
  variant: LogitVariant,
  cap: number,
  gain: number,
): Value {
  const q = mul(qk.q, sigma)
  const k = mul(qk.k, sigma)
  const v = zeros([KEYS, 1])
  if (variant === 'normed') {
    return attention(rmsNorm(q, WIDTH), rmsNorm(k, WIDTH), v, { scale: (gain * gain) / Math.sqrt(WIDTH) }).weights
  }
  return attention(q, k, v, variant === 'capped' ? { softCap: cap } : {}).weights
}

/** Mean entropy (nats) of the attention rows of one variant at each weight scale. */
export function entropyCurve(
  qk: { q: Value; k: Value },
  sigmas: readonly number[],
  variant: LogitVariant,
  cap: number,
  gain: number,
): number[] {
  return sigmas.map((s) => toFlat(mean(entropy(weightsAt(qk, s, variant, cap, gain), { axis: -1 })))[0] ?? Number.NaN)
}

/** Query 0's weights over the keys, sorted from largest to smallest. */
export function sortedWeights(
  qk: { q: Value; k: Value },
  sigma: number,
  variant: LogitVariant,
  cap: number,
  gain: number,
): number[] {
  return toFlat(weightsAt(qk, sigma, variant, cap, gain))
    .slice(0, KEYS)
    .sort((a, b) => b - a)
}
