import { type TuningCurve, type TuningInput, tuningCurves } from './tuning'

/** Validation curves of gradient boosting for two rates and two depths, in the stage worker. */
export function curves(input: TuningInput, progress: (fraction: number) => void): TuningCurve[] {
  return tuningCurves(input, progress)
}
