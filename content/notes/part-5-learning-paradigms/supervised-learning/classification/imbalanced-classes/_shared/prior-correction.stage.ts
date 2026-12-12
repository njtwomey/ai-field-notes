/**
 * The stage-worker entry of the calibration-under-imbalance figure: a rebalanced classifier's reliability before and
 * after prior correction, Platt scaling and isotonic regression (`prior-correction.ts`), returning plain arrays.
 */
import { type CalibrationStudy, type CalibrationStudyInput, calibrationStudy } from './prior-correction'

/** The four estimates' reliability curves and scores, Platt's fitted map and the distortion curve. */
export function calibrationRun(input: CalibrationStudyInput, progress: (fraction: number) => void): CalibrationStudy {
  return calibrationStudy(input, progress)
}
