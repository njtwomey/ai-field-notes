/**
 * Attention over scalar keys read as kernel regression, for the attention-as-kernel-smoothing figure. Composed from
 * engine `attention` (scores q·k / τ, with or without the key-norm bias −k² / 2τ) and engine `nadarayaWatson`
 * (Gaussian kernel of bandwidth h = √τ).
 */
import { attention } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { nadarayaWatson } from 'omai-engine/stats/smoothing'
import { toArray, toFlat } from 'omai-engine/tensor'

/** Keys lie in [−SPAN, SPAN]. */
export const SPAN = 3

export interface KeyValuePairs {
  /** Scalar keys, sorted, at least 0.3 apart. */
  readonly keys: number[]
  /** Scalar values, sin(1.2 k) plus Gaussian noise of standard deviation 0.25. */
  readonly values: number[]
}

/** n keys spread over [−3, 3] with jitter, and noisy values of a sine. */
export function samplePairs(seed: number, n: number): KeyValuePairs {
  const g = new Generator(keyFromPath(seed, n))
  const jitter = toFlat(g.uniform([n]))
  const noise = toFlat(g.normal([n]))
  const gap = (2 * SPAN) / n
  const keys = jitter.map((u, j) => -SPAN + gap * (j + 0.5) + 0.5 * gap * (u - 0.5))
  const values = keys.map((k, j) => Math.sin(1.2 * k) + 0.25 * noise[j])
  return { keys, values }
}

export interface AttentionReadout {
  /** The attention output at each query. */
  readonly output: number[]
  /** The weights over the keys, one row per query. */
  readonly weights: number[][]
}

export interface KernelAttention {
  /** Scores −(q − k)² / 2τ: dot-product scores q·k / τ plus the bias −k² / 2τ. */
  readonly distance: AttentionReadout
  /** Plain dot-product scores q·k / τ. */
  readonly dot: AttentionReadout
}

/** Softmax attention of scalar queries over the pairs at temperature τ, with and without the key-norm bias. */
export function kernelAttention(pairs: KeyValuePairs, queries: number[], tau: number): KernelAttention {
  const K = pairs.keys.map((k) => [k])
  const V = pairs.values.map((v) => [v])
  const Q = queries.map((q) => [q])
  const bias = queries.map(() => pairs.keys.map((k) => -(k * k) / (2 * tau)))
  const read = (r: ReturnType<typeof attention>): AttentionReadout => ({
    output: toFlat(r.output),
    weights: toArray(r.weights) as number[][],
  })
  return {
    distance: read(attention(Q, K, V, { scale: 1 / tau, bias })),
    dot: read(attention(Q, K, V, { scale: 1 / tau })),
  }
}

/** The Nadaraya–Watson estimate with a Gaussian kernel of bandwidth h at each query. */
export const gaussianSmoother = (pairs: KeyValuePairs, queries: number[], h: number): number[] =>
  toFlat(nadarayaWatson(pairs.keys, pairs.values, queries, { bandwidth: h, kernel: 'gaussian' }))
