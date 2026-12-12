/**
 * The stage-worker entry of the label-shift figure: three estimates of the target class shares and their error against
 * the target sample size (`label-shift.ts`), returning plain arrays.
 */
import { type LabelShiftInput, type LabelShiftStudy, labelShiftStudy } from './label-shift'

/** The estimates on one target sample, the decision regions and the error sweep. */
export function labelShiftRun(input: LabelShiftInput, progress: (fraction: number) => void): LabelShiftStudy {
  return labelShiftStudy(input, progress)
}
