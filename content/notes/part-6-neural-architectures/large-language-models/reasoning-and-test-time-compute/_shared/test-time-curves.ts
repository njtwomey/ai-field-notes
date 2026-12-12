/**
 * Helpers for the test-time compute figures of the reasoning chapter: the score densities of a reward model whose
 * scores are a two-component normal mixture (for drawing; best-of-N itself is the engine's `bestOfNCurve`), and the
 * accuracy over rounds of self-revision as a two-state Markov chain. Coverage, majority votes and verifier selection
 * are the engine's `passAtKExact`, `majorityVoteAccuracy`, `majorityVoteLimit`, `verifierSelectionAccuracy` and
 * `verifierCeiling`.
 */
import { normalPdf } from 'omai-engine/numerics/special'
import { toFlat, type Tensor } from 'omai-engine/tensor'

const flat = (v: unknown): number[] => [...toFlat(v as Tensor)]

/**
 * A reward model's scores on sampled answers: a correct answer scores N(separation, 1) and a wrong one
 * N(0, wrongSpread²). A spread above 1 gives wrong answers a heavier upper tail than correct ones.
 */
export interface ScoreModel {
  /** The chance that one sample is correct. */
  readonly p: number
  /** The mean score of a correct answer, in units of its standard deviation. */
  readonly separation: number
  /** The standard deviation of a wrong answer's score. */
  readonly wrongSpread: number
}

/** The score grid of a model: wide enough for the maximum of a few thousand samples. */
export function scoreGrid(model: ScoreModel, points = 2401): number[] {
  const lo = -7 * Math.max(1, model.wrongSpread)
  const hi = Math.max(model.separation, 0) + 7 * Math.max(1, model.wrongSpread)
  return Array.from({ length: points }, (_, i) => lo + ((hi - lo) * i) / (points - 1))
}

/** The densities of a correct and of a wrong answer's score on a grid, each weighted by its share of samples. */
export function scoreDensities(model: ScoreModel, xs: readonly number[]): { correct: number[]; wrong: number[] } {
  const { p, separation: d, wrongSpread: s } = model
  const correct = flat(normalPdf(xs.map((x) => x - d))).map((v) => p * v)
  const wrong = flat(normalPdf(xs.map((x) => x / s))).map((v) => ((1 - p) * v) / s)
  return { correct, wrong }
}

/**
 * Accuracy over rounds of self-revision as a two-state Markov chain: a wrong answer becomes right with probability
 * fix, a right one becomes wrong with probability spoil. a_(t+1) = a_t (1 − spoil) + (1 − a_t) fix, which tends to
 * fix / (fix + spoil).
 */
export function refinementAccuracy(start: number, fix: number, spoil: number, rounds: number): number[] {
  const out = [start]
  for (let r = 1; r <= rounds; r++) {
    const a = out[r - 1]
    out.push(a * (1 - spoil) + (1 - a) * fix)
  }
  return out
}

/** The fixed point of {@link refinementAccuracy}: fix / (fix + spoil), or the start when neither moves. */
export const refinementLimit = (start: number, fix: number, spoil: number): number =>
  fix + spoil > 0 ? fix / (fix + spoil) : start
