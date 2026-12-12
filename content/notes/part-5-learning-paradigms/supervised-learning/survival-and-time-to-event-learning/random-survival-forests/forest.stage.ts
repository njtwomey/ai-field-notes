import { forestStudy, type ForestStudyInput, type ForestStudyResult } from '../_shared/forest'

/** The random survival forest, the Cox fit and their test scores, in the stage worker. */
export function study(input: ForestStudyInput, progress: (fraction: number) => void): ForestStudyResult {
  return forestStudy(input, progress)
}
