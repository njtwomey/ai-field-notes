/**
 * In-context learning of a lookup table by an induction circuit. The prompt lists demonstration pairs (x, y) of
 * distinct tokens and then asks for every x again in a shuffled order, each followed by its y. The model is the planted
 * two-layer induction circuit of the interpreting-transformers chapter, whose weights are set by hand: at the second
 * mention of x its induction head attends to the token after the first mention, which is y, and copies it. The trace
 * records, for every label y in the prompt, the probability the model gave it and where the induction head looked.
 */
import { headReadouts } from 'omai-engine/explain'
import { keyFromPath, permutation } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import {
  BOS,
  knockOut,
  nextTokenProbabilities,
  plantedInduction,
  TOKEN_NAMES,
  TOKENS,
} from '../../../transformers/interpreting-transformers/_shared/circuits'

export { TOKEN_NAMES, TOKENS }

/** At most four pairs: the inputs and labels of all pairs are distinct tokens out of eight. */
export const MAX_PAIRS = TOKENS / 2

/** One label of the prompt and what the model did when it had to predict it. */
export interface LabelStep {
  /** Position of the label y in the prompt. */
  readonly position: number
  /** 1 for the demonstrations, 2 for the repeated questions. */
  readonly round: 1 | 2
  /** The input x just before it and the label itself. */
  readonly input: number
  readonly label: number
  /** The probability the model gave the label, reading the prompt up to and including x. */
  readonly probability: number
  /** The token the model ranked first there and its probability. */
  readonly predicted: number
  readonly top: number
  /** The induction head's attention from the position of x over positions 0 to that position. */
  readonly attention: readonly number[]
}

/** A prompt of demonstrations and repeated questions with its trace. */
export interface DemonstrationTrace {
  readonly tokens: readonly number[]
  readonly steps: readonly LabelStep[]
}

/**
 * Build the prompt and run the planted circuit on it.
 *
 * @param seed - Integer seed for the pairs and the order of the questions.
 * @param pairs - The number of demonstration pairs (1 to {@link MAX_PAIRS}).
 * @param ablate - Knock out the induction head (layer 1, head 0) by replacing its output with zeros.
 * @returns The prompt and one step per label.
 */
export function demonstrationTrace(seed: number, pairs: number, ablate: boolean): DemonstrationTrace {
  const k = Math.max(1, Math.min(MAX_PAIRS, Math.round(pairs)))
  const shuffled = Array.from(toFlat(permutation(keyFromPath(seed, 1), TOKENS)))
  const xs = shuffled.slice(0, k)
  const ys = shuffled.slice(k, 2 * k)
  const order = Array.from(toFlat(permutation(keyFromPath(seed, 2), k)))
  const tokens = [BOS]
  const rounds: (1 | 2)[] = []
  for (let i = 0; i < k; i++) {
    tokens.push(xs[i] ?? 0, ys[i] ?? 0)
    rounds.push(1)
  }
  for (const i of order) {
    tokens.push(xs[i] ?? 0, ys[i] ?? 0)
    rounds.push(2)
  }

  const { model } = plantedInduction()
  const hook = ablate ? knockOut(1, 0) : undefined
  const probabilities = nextTokenProbabilities(model, tokens, hook)
  // Layer 1, head 0 is the induction head; weights are `[layer, head, query, key]`.
  const weights = toArray(headReadouts(model, tokens, { hook }).weights) as number[][][][]
  const induction = weights[1]?.[0] ?? []
  const steps = rounds.map((round, j) => {
    const position = 2 + 2 * j
    const query = position - 1
    const row = probabilities[query] ?? []
    const label = tokens[position] ?? 0
    const predicted = row.reduce((best, p, t) => (p > (row[best] ?? -1) ? t : best), 0)
    return {
      position,
      round,
      input: tokens[query] ?? 0,
      label,
      probability: row[label] ?? Number.NaN,
      predicted,
      top: row[predicted] ?? Number.NaN,
      attention: (induction[query] ?? []).slice(0, query + 1),
    }
  })
  return { tokens, steps }
}
