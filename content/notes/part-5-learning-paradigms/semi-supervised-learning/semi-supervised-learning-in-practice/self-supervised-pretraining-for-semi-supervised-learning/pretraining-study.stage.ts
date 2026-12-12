/**
 * The pretraining study of the PretrainFineTuneDistil figure, run in the site's stage worker (under a second on the
 * main thread): the four pipelines on one point cloud for every label count.
 */
import { type Problem, runStudy, type Study } from './pretraining-study'

/** The input of {@link pretrainingStudy}. */
export interface PretrainingStudyInput {
  readonly problem: Problem
  readonly seed: number
}

/** The study for one problem and data seed, with the inputs it was made with. */
export function pretrainingStudy(input: PretrainingStudyInput): PretrainingStudyInput & { readonly study: Study } {
  return { ...input, study: runStudy(input.problem, input.seed) }
}
