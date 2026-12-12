/**
 * Lag-copy binary sequences for the figure of the autoregressive-models chapter index: the first g elements are fair
 * coin flips and every later element copies the element g places back, flipped with probability epsilon. The process is
 * a Markov chain of order g whose element i depends on element i - g alone, so its exact conditional entropies are
 * known: 1 bit for each of the first g elements and H(epsilon) bits for each later one. A model whose conditionals
 * cannot see g elements back gets no information from the past and pays 1 bit for every element.
 */
import { binaryEntropy } from 'omai-engine/information'
import { bernoulli, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** Sequence length d of the figure. */
export const SEQUENCE_LENGTH = 12

/**
 * Draw n lag-copy sequences.
 *
 * @param n - The number of sequences.
 * @param options - The length d, the lag g (1 to d - 1), the flip probability epsilon in [0, 0.5], the seed and the
 *   stream (an integer that separates training from held-out draws).
 * @returns n rows of d values in {0, 1}.
 */
export function lagCopySequences(
  n: number,
  options: {
    readonly d: number
    readonly lag: number
    readonly flip: number
    readonly seed: number
    readonly stream: number
  },
): number[][] {
  const { d, lag, flip, seed, stream } = options
  const coins = toArray(bernoulli(keyFromPath(seed, stream, 1), 0.5, [n, d])) as boolean[][]
  const flips = toArray(bernoulli(keyFromPath(seed, stream, 2), flip, [n, d])) as boolean[][]
  return coins.map((row, r) => {
    const x: number[] = []
    for (let i = 0; i < d; i++) {
      const own = row[i] ? 1 : 0
      x.push(i < lag ? own : (x[i - lag] ?? 0) ^ (flips[r]?.[i] ? 1 : 0))
    }
    return x
  })
}

/**
 * The exact conditional entropy of each element given all earlier ones, in bits: 1 for the first g elements and
 * H(epsilon) after them (the engine's binaryEntropy in base 2).
 */
export function trueConditionalBits(d: number, lag: number, flip: number): number[] {
  const h = toFlat(binaryEntropy([flip], { base: 2 }))[0] ?? 0
  return Array.from({ length: d }, (_, i) => (i < lag ? 1 : h))
}
