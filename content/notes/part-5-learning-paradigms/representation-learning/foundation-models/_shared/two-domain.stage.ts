/**
 * The two-domain adaptation studies of the FrozenOrFineTuned and ShiftedAccuracy figures, in the site's stage worker
 * (about 2 s for the label sweep, 0.5 s for the shift study).
 */
import {
  type LabelSweepInput,
  type LabelSweepResult,
  labelSweep as runLabelSweep,
  type ShiftStudyInput,
  type ShiftStudyResult,
  shiftStudy as runShiftStudy,
} from './two-domain'

/** Each route's target accuracy against the number of labelled examples, with the progress of training. */
export function labelSweep(input: LabelSweepInput, progress: (fraction: number) => void): LabelSweepResult {
  return runLabelSweep(input, progress)
}

/** Each route's accuracy and calibration error against the size of the shift, with the progress of training. */
export function shiftStudy(input: ShiftStudyInput, progress: (fraction: number) => void): ShiftStudyResult {
  return runShiftStudy(input, progress)
}
