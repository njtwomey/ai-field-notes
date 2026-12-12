/**
 * The toy model of the beam-search note: three tokens A, B, C and an end token that also starts every sequence (as
 * GPT-2's end-of-text token does), with next-token probabilities chosen so that greedy decoding and beam search
 * disagree. The model is omai-engine's `bigramLanguageModel` with log-probabilities as logits; the search is its
 * `beamSearchAlgorithm`, recorded step by step for a figure to play back, and greedy decoding is its `generate`.
 */
import { beamSearchAlgorithm, bigramLanguageModel, generate, type BeamState } from 'omai-engine/nn'
import { iterate } from 'omai-engine/trace'

/** Token labels: token i is TOKENS[i]. */
export const TOKENS = ['A', 'B', 'C', '⟨end⟩'] as const

/** The end token, which also starts every sequence. */
export const END = 3

/** Row i is the distribution of the token after token i (A, B, C, end). The start never ends at once. */
export const NEXT: readonly (readonly number[])[] = [
  [0.1, 0.35, 0.3, 0.25],
  [0.05, 0.05, 0.8, 0.1],
  [0.2, 0.1, 0.1, 0.6],
  [0.5, 0.4, 0.1, 1e-9],
]

/** Steps the figure plays (generated tokens). */
export const MAX_STEPS = 5

const MODEL = bigramLanguageModel(NEXT.map((row) => row.map(Math.log)))

/** GNMT's length penalty ((5 + length) / 6)^alpha, which divides a hypothesis's log-probability. */
export const lengthPenalty = (length: number, alpha: number) => ((5 + length) / 6) ** alpha

/**
 * Beam search on the toy model from the start token, one state per step (the start first), each with its own copy
 * of the search tree.
 *
 * @param width - The beam width B.
 * @param alpha - The length-penalty exponent (0: rank by log-probability).
 * @returns The states after 0, 1, ..., MAX_STEPS steps.
 */
export function beamTrace(width: number, alpha: number): BeamState[] {
  const search = beamSearchAlgorithm(MODEL, [END], {
    beamWidth: width,
    maxNewTokens: MAX_STEPS,
    lengthPenalty: alpha,
    eosId: END,
    recordTree: true,
  })
  return Array.from(iterate(search, { maxSteps: MAX_STEPS }), (s) => ({ ...s.state, tree: s.state.tree?.slice() }))
}

/** Greedy decoding on the toy model: the tokens up to the end token and the cumulative log-probability after each. */
export function greedyPath(): { tokens: number[]; logprobs: number[] } {
  const r = generate(MODEL, [END], { maxNewTokens: MAX_STEPS, sample: false, eosId: END, recordDistributions: true })
  let total = 0
  const logprobs = (r.steps ?? []).map((s) => (total += s.logprob))
  return { tokens: [...r.generated], logprobs }
}
