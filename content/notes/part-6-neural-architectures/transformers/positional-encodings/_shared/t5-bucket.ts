/**
 * T5's relative-position buckets (Raffel et al. 2020; Hugging Face's `_relative_position_bucket`), composed from
 * omai-engine tensor operations until the engine has them (gap NF-2: `t5RelativeBucket`).
 */
import { abs, add, div, less, log, minimum, mul, neg, tensor, toFlat, trunc, where } from 'omai-engine/tensor'

/** Options of {@link t5RelativeBuckets}. */
export type T5BucketOptions = {
  /** Number of buckets (default 32). */
  buckets?: number
  /** Distances from this on share the last bucket (default 128). */
  maxDistance?: number
  /** Separate halves for keys before and after the query (encoder; default true). False: a causal decoder. */
  bidirectional?: boolean
}

/**
 * The bucket of each relative position r = key − query: exact buckets for small distances, logarithmically wider ones
 * up to `maxDistance`, and with `bidirectional` a separate half for keys after the query. Without it every key after
 * the query falls in bucket 0.
 */
export function t5RelativeBuckets(relative: readonly number[], options: T5BucketOptions = {}): number[] {
  const { buckets = 32, maxDistance = 128, bidirectional = true } = options
  const r = tensor(relative)
  const half = bidirectional ? Math.floor(buckets / 2) : buckets
  const side = bidirectional ? where(less(0, r), half, 0) : 0
  const distance = bidirectional ? abs(r) : neg(minimum(r, 0))
  const exact = Math.floor(half / 2)
  const spread = mul(div(log(div(distance, exact)), Math.log(maxDistance / exact)), half - exact)
  const large = minimum(add(exact, trunc(spread)), half - 1)
  return toFlat(add(side, where(less(distance, exact), distance, large)))
}
