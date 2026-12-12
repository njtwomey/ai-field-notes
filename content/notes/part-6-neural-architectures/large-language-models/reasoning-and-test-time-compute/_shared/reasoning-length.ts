/**
 * A model of capping and training the length of a reasoning trace, for the controlling-reasoning-length figure. A
 * problem needs R thinking tokens before the model holds its answer, with ln R ~ N(ln m, s²) for a difficulty class of
 * median m. A trace that reaches R is right with probability SOLVE; a trace cut off by the cap B before R ends in a
 * guess, right with probability GUESS. After it has the answer the model keeps checking and would stop on its own at
 * κR (κ ≥ 1, the overthinking factor), so under a cap it spends min(κR, B) tokens. Closed forms from omai-engine's
 * `logNormal` (cdf, sf) and `limitedMean`; SOLVE and GUESS are those of the training toy in reasoning-training.ts.
 */
import { limitedMean, logNormal } from 'omai-engine/dists'
import { toFlat, type Tensor } from 'omai-engine/tensor'
import { GUESS, SOLVE } from './reasoning-training'

/** A class of problems: the median and log-scale spread of the thinking length R its problems need. */
export interface Difficulty {
  readonly median: number
  readonly spread: number
}

const flat = (v: unknown): number[] => [...toFlat(v as Tensor)]

/** Accuracy under each cap B: GUESS + (SOLVE − GUESS) Pr(R ≤ B). */
export function cappedAccuracy(caps: readonly number[], d: Difficulty): number[] {
  const solved = flat(logNormal(Math.log(d.median), d.spread).cdf([...caps]))
  return solved.map((f) => GUESS + (SOLVE - GUESS) * f)
}

/**
 * Mean thinking tokens spent under each cap B, the limited mean E[min(κR, B)] of the natural length Y = κR (the engine's
 * `limitedMean` of a log-normal).
 */
export function cappedTokens(caps: readonly number[], d: Difficulty, factor: number): number[] {
  return flat(limitedMean(logNormal(Math.log(factor * d.median), d.spread), [...caps]))
}

/** The share of traces the cap cuts off, Pr(κR > B). */
export function cutShare(caps: readonly number[], d: Difficulty, factor: number): number[] {
  return flat(logNormal(Math.log(factor * d.median), d.spread).sf([...caps]))
}

/** Input of {@link lengthStudy}. */
export interface LengthStudyInput {
  readonly caps: readonly number[]
  readonly easy: Difficulty
  readonly hard: Difficulty
  /** Share of hard problems in the mix, in [0, 1]. */
  readonly hardShare: number
  /** Overthinking factor κ of the model as trained for accuracy alone. */
  readonly verbose: number
  /** Overthinking factor κ of the same model after training with a length penalty. */
  readonly concise: number
}

/** Accuracy, tokens spent and the share of cut traces against the cap, per class and for the mix. */
export interface LengthStudy {
  readonly easyAccuracy: number[]
  readonly hardAccuracy: number[]
  readonly mixAccuracy: number[]
  /** Mean tokens per problem of the mix, verbose and concise model. */
  readonly verboseTokens: number[]
  readonly conciseTokens: number[]
  /** Share of the verbose model's traces that the cap cuts off. */
  readonly verboseCut: number[]
}

/** The curves of the figure: both models solve a problem iff the cap covers its need, so they share one accuracy. */
export function lengthStudy(input: LengthStudyInput): LengthStudy {
  const { caps, easy, hard, hardShare: h, verbose, concise } = input
  const mix = (a: number[], b: number[]) => a.map((v, i) => (1 - h) * v + h * b[i])
  const easyAccuracy = cappedAccuracy(caps, easy)
  const hardAccuracy = cappedAccuracy(caps, hard)
  return {
    easyAccuracy,
    hardAccuracy,
    mixAccuracy: mix(easyAccuracy, hardAccuracy),
    verboseTokens: mix(cappedTokens(caps, easy, verbose), cappedTokens(caps, hard, verbose)),
    conciseTokens: mix(cappedTokens(caps, easy, concise), cappedTokens(caps, hard, concise)),
    verboseCut: mix(cutShare(caps, easy, verbose), cutShare(caps, hard, verbose)),
  }
}
