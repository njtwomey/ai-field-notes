import { type BinsInput, type BinsResult, validationAgainstBins } from './histogram'

/** Validation error of histogram boosting against the number of bins, in the stage worker. */
export function bins(input: BinsInput, progress: (fraction: number) => void): BinsResult {
  return validationAgainstBins(input, progress)
}
