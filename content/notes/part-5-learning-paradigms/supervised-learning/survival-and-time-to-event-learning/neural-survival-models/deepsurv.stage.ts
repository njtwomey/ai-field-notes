import { trainDeepSurv, type DeepSurvInput, type DeepSurvResult } from '../_shared/deepsurv'

/** The DeepSurv network and the linear Cox model on the interaction cohort, in the stage worker. */
export function train(input: DeepSurvInput, progress: (fraction: number) => void): DeepSurvResult {
  return trainDeepSurv(input, progress)
}
