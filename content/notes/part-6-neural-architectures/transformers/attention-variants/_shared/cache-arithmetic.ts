/**
 * Closed-form KV-cache sizes and decode-time arithmetic intensity of the attention variants in this chapter, for the
 * figures of the notes on grouped-query and multi-head latent attention. The cache sizes stand in for the missing
 * omai-engine `kvCacheBytes` (see OMAI_ENGINE_GAPS.md, training-and-analysis-1 and attention-variants-1), extended to
 * latent attention. Conventions: one multiply-add is two FLOPs; only the attention over the cache is counted (scores
 * and the weighted sum), not the projections, so the intensity is that of the cache reads during one decoding step.
 */

/** Bytes in a gibibyte. */
export const GIB = 2 ** 30

/** Peak dense 16-bit FLOP/s and memory bandwidth of an NVIDIA H100 SXM (989 TFLOP/s, 3.35 TB/s). */
export const H100 = { peakFlops: 989e12, bandwidth: 3.35e12 } as const

/** The H100's ridge point: FLOPs it can do per byte it reads (about 295). */
export const H100_RIDGE = H100.peakFlops / H100.bandwidth

/** Numbers cached per token and layer by grouped-query attention with g key-value heads of width d_h: 2 g d_h. */
export const gqaNumbers = (kvHeads: number, headWidth: number): number => 2 * kvHeads * headWidth

/** Numbers cached per token and layer by multi-head latent attention: the latent c (d_c) and the shared rotary key (d_R). */
export const mlaNumbers = (latent: number, ropeWidth: number): number => latent + ropeWidth

/** Bytes of cache for a model: numbers per token and layer × layers × tokens × batch × bytes per number. */
export const cacheBytes = (
  perTokenLayer: number,
  layers: number,
  tokens: number,
  batch: number,
  bytes: number,
): number => perTokenLayer * layers * tokens * batch * bytes

/**
 * FLOPs per byte of cache read when one new token of grouped-query attention attends to the cache: per cached token the
 * h query heads do a score and a weighted sum of width d_h each (4 h d_h FLOPs), and the token's 2 g d_h numbers are
 * read once, so the ratio is 2 h / (g b) for b bytes per number.
 */
export const gqaIntensity = (heads: number, kvHeads: number, bytes: number): number => (2 * heads) / (kvHeads * bytes)

/**
 * FLOPs per byte of cache read by multi-head latent attention with absorbed up-projections: per cached token each of the
 * n_h heads scores a vector of width d_c + d_R and adds the d_c-wide latent to its output, 2 n_h (2 d_c + d_R) FLOPs,
 * for (d_c + d_R) b bytes read.
 */
export const mlaIntensity = (heads: number, latent: number, ropeWidth: number, bytes: number): number =>
  (2 * heads * (2 * latent + ropeWidth)) / ((latent + ropeWidth) * bytes)

/** The divisors of n in increasing order: the numbers of key-value heads that split n query heads evenly. */
export function divisors(n: number): number[] {
  const m = Math.max(1, Math.round(n))
  return Array.from({ length: m }, (_, i) => i + 1).filter((g) => m % g === 0)
}

/** The group of each of h query heads when g key-value heads serve them: head i reads key-value head floor(i / (h / g)). */
export const groupOf = (head: number, heads: number, kvHeads: number): number =>
  Math.floor(head / Math.max(1, heads / kvHeads))
