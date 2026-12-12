/**
 * The counting demonstration of the note on NoPE, composed from omai-engine calls. One attention head with a zero query
 * projection gives every visible key the same score, so with a causal mask query t (1-based) averages the values of
 * the first t tokens, and without a mask every query averages all n. Two signals of position follow from that average:
 * the share of a start-token feature, exactly 1 / t, and, with no start token, the squared length of the average of t
 * random embeddings, whose expectation is d / t for embeddings drawn from N(0, I_d).
 */
import { attention } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { concat, mean, square, sum, tensor, toArray, toFlat, zeros, type Value } from 'omai-engine/tensor'

/** The input of {@link countingDemo}. */
export interface CountingInput {
  /** Sequence length n. */
  readonly length: number
  /** Embedding width d. */
  readonly width: number
  /** Random sequences drawn. */
  readonly draws: number
  /** Causal mask (true) or full bidirectional attention (false). */
  readonly causal: boolean
  readonly seed: number
}

/** The readouts: one value per position t = 1, ..., n. */
export interface CountingResult {
  readonly positions: number[]
  /** The head's output on the start-token feature: 1 / t with the mask, 1 / n without. */
  readonly startShare: number[]
  /** `[draw][t]`: squared length of the head's output on random embeddings, divided by d. */
  readonly normSquared: number[][]
  /** `[draw][t]`: the position read from it, d / (squared length). */
  readonly estimate: number[][]
  /** The mean over draws of the squared length divided by d, `[t]`. */
  readonly meanNormSquared: number[]
}

/** The uniform head: zero queries, so the weights are 1 / (number of visible keys); returns the output `[n, dv]`. */
function uniformHead(values: Value, n: number, causal: boolean): Value {
  const q = zeros([n, 1])
  const k = zeros([n, 1])
  return attention(q, k, values, { causal }).output
}

/** Run the head on a start-token sequence and on `draws` random sequences. */
export function countingDemo(input: CountingInput): CountingResult {
  const n = Math.max(2, Math.round(input.length))
  const d = Math.max(1, Math.round(input.width))
  const draws = Math.max(1, Math.round(input.draws))
  const positions = Array.from({ length: n }, (_, i) => i + 1)
  // The start-token feature: 1 at position 1, 0 elsewhere.
  const start = tensor(positions.map((t) => [t === 1 ? 1 : 0]))
  const startShare = toFlat(uniformHead(start, n, input.causal))
  const normSquared: number[][] = []
  for (let r = 0; r < draws; r++) {
    const x = new Generator(keyFromPath(input.seed, r)).normal([n, d])
    const out = uniformHead(x, n, input.causal)
    normSquared.push(toFlat(sum(square(out), -1)).map((v) => v / d))
  }
  const stacked = concat(
    normSquared.map((row) => tensor([row])),
    0,
  )
  return {
    positions,
    startShare,
    normSquared,
    estimate: normSquared.map((row) => row.map((v) => 1 / v)),
    meanNormSquared: toArray(mean(stacked, 0)) as number[],
  }
}
