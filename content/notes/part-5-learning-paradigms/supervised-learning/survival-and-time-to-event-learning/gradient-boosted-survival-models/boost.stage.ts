import { boostStudy, type BoostStudyInput, type BoostStudyResult } from '../_shared/boosted-cox'

/** Boosted and linear Cox on the U-shaped cohort, in the stage worker. */
export function study(input: BoostStudyInput, progress: (fraction: number) => void): BoostStudyResult {
  return boostStudy(input, progress)
}
