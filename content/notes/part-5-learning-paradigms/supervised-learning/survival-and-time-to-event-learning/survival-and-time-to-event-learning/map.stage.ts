import { mapStudy, type MapStudyInput, type MapStudyResult } from '../_shared/chapter-map'

/** The linear Cox fit, the random survival forest and their test scores for one scenario, in the stage worker. */
export function study(input: MapStudyInput, progress: (fraction: number) => void): MapStudyResult {
  return mapStudy(input, progress)
}
