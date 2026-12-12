/**
 * The error curve of the MisspecifiedEm figure, run in the site's stage worker (over a second on the main thread):
 * the exact error after semi-supervised EM, averaged over repeated samples, for each number of unlabelled points.
 */
import { drawLineSample, type LineMixtureProblem, ruleError } from '../_shared/line-mixtures'
import { lineRule, semiSupervisedEm } from '../_shared/semi-supervised-em'

/** The input of {@link emErrorCurve}. */
export interface EmCurveInput {
  /** A name for the settings, handed back with the result so the page can tell an old curve from a new one. */
  readonly tag: string
  readonly problem: LineMixtureProblem
  readonly perClass: number
  readonly lambda: number
  readonly seed: number
  readonly uGrid: readonly number[]
  readonly repeats: number
  readonly maxSteps: number
}

/** The mean error of the labels-only fit and of EM at each unlabelled count, with the input it was made with. */
export function emErrorCurve(
  input: EmCurveInput,
  progress: (fraction: number) => void,
): { readonly input: EmCurveInput; readonly supervised: number; readonly ssl: number[] } {
  const { problem, perClass, lambda, seed, repeats, maxSteps } = input
  const total = input.uGrid.length + 1
  let done = 0
  const errors = (count: number, weight: number) => {
    let e = 0
    for (let r = 0; r < repeats; r++) {
      const smp = drawLineSample(problem, [seed, 'repeat', r], perClass, count)
      const states = semiSupervisedEm(
        { x: smp.x.map((v) => [v]), labels: smp.labels, classes: 2 },
        { unlabelledWeight: weight, varianceFloor: 0.01, tolerance: 1e-7 },
        maxSteps,
      )
      e += ruleError(problem, lineRule(states[states.length - 1]))
    }
    progress(++done / total)
    return e / repeats
  }
  return { input, supervised: errors(0, 0), ssl: input.uGrid.map((c) => errors(c, lambda)) }
}
