import { validationCurves, type CurveInput, type CurveStudy } from './early-stopping-run'

/** Train the network of the early-stopping figure in the stage worker. */
export function study(input: CurveInput, progress: (fraction: number) => void): CurveStudy {
  return validationCurves(input, progress)
}
