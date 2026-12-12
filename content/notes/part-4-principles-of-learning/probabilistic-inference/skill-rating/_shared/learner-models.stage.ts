/**
 * The learner-model comparison of the zero-inflated learner models figure, run in the site's stage worker: simulated
 * responses and the IRT, linear KTM and IRT-ZILM fits (a few hundred L-BFGS steps on omai-engine's autodiff).
 */
import { learnerModelRun, learnerResponses, type LearnerModelResult } from './learnerModels'

export interface LearnerStudyInput {
  readonly students: number
  readonly rate: number
  readonly items: number
  readonly attempts: number
  readonly spread: number
  readonly seed: number
  readonly maxSteps: number
}

export interface LearnerStudy {
  readonly input: LearnerStudyInput
  readonly truth: {
    readonly ability: Float64Array
    readonly difficulty: Float64Array
    readonly conditionCount: Int32Array
  }
  readonly results: LearnerModelResult[]
}

export function learnerStudy(input: LearnerStudyInput, progress: (fraction: number) => void): LearnerStudy {
  const { students, rate, items, attempts, spread, seed, maxSteps } = input
  const data = learnerResponses(seed, {
    students,
    items,
    attempts: Math.min(attempts, items),
    difficultySpread: spread,
    inflation: { dyslexia: rate, dyscalculia: rate, spd: rate },
    baseRate: 0.02,
  })
  progress(0.1)
  const run = learnerModelRun(data, { seed, maxSteps })
  progress(1)
  return {
    input,
    truth: { ability: data.ability, difficulty: data.difficulty, conditionCount: data.conditionCount },
    results: run.results,
  }
}
