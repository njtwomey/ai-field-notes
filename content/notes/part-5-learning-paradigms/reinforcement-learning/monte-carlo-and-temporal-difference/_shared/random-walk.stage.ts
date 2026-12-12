/**
 * The random-walk studies of the n-step, eligibility-trace and random-walk notes, run in the stage worker: error
 * against step size for a family of methods, and learning curves with the estimates of one run.
 */
import { errorCurve, estimatesByEpisode, type Method, sweep, type TraceKind, WALK19, walkEpisodes } from './random-walk'

/** Errors indexed `[member][step size]`: the mean RMS error over the 19 states and the first episodes. */
export type SweepResult = { readonly errors: number[][] }

export type NStepStudyInput = {
  readonly runs: number
  readonly episodes: number
  readonly seed: number
  readonly ns: readonly number[]
  readonly alphas: readonly number[]
}

/** n-step TD on the 19-state walk: one error curve over the step sizes per n. */
export function nStepStudy(input: NStepStudyInput, progress: (fraction: number) => void): SweepResult {
  const runs = walkEpisodes(WALK19, input.runs, input.episodes, input.seed)
  const errors = input.ns.map((n, i) => {
    const row = sweep(WALK19, { kind: 'n-step', n }, input.alphas, runs)
    progress((i + 1) / input.ns.length)
    return row
  })
  return { errors }
}

export type LambdaStudyInput = {
  readonly runs: number
  readonly episodes: number
  readonly seed: number
  readonly trace: TraceKind
  readonly lambdas: readonly number[]
  readonly alphas: readonly number[]
}

/** TD(λ) on the 19-state walk: one error curve over the step sizes per λ. */
export function lambdaStudy(input: LambdaStudyInput, progress: (fraction: number) => void): SweepResult {
  const runs = walkEpisodes(WALK19, input.runs, input.episodes, input.seed)
  const errors = input.lambdas.map((lambda, i) => {
    const row = sweep(WALK19, { kind: 'td-lambda', lambda, trace: input.trace }, input.alphas, runs)
    progress((i + 1) / input.lambdas.length)
    return row
  })
  return { errors }
}

export type RaceInput = {
  readonly runs: number
  readonly episodes: number
  readonly seed: number
  readonly entries: readonly { readonly method: Method; readonly alpha: number }[]
}

export type RaceResult = {
  /** RMS error after each episode (index 0 before any), averaged over the runs, per entry. */
  readonly curves: number[][]
  /** The estimates of the first run after each episode, per entry: `[entry][episode][state]`. */
  readonly estimates: number[][][]
}

/** Several methods on the same episodes of the 19-state walk. */
export function walkRace(input: RaceInput, progress: (fraction: number) => void): RaceResult {
  const runs = walkEpisodes(WALK19, input.runs, input.episodes, input.seed)
  const curves: number[][] = []
  const estimates: number[][][] = []
  input.entries.forEach(({ method, alpha }, i) => {
    curves.push(errorCurve(WALK19, method, alpha, runs))
    estimates.push(estimatesByEpisode(WALK19, method, alpha, runs[0]))
    progress((i + 1) / input.entries.length)
  })
  return { curves, estimates }
}
