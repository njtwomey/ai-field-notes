import { calibrationStudy, type CalibrationInput, type CalibrationStudy } from './calibration-run'

/** Train the plain and the label-smoothed network in the stage worker. */
export function study(input: CalibrationInput, progress: (fraction: number) => void): CalibrationStudy {
  return calibrationStudy(input, progress)
}
