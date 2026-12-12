import { type LossInput, type LossResult, lossFits } from './losses'

/** Gradient boosting under four regression losses on one sample with outliers, in the stage worker. */
export function fits(input: LossInput, progress: (fraction: number) => void): LossResult {
  return lossFits(input, progress)
}
