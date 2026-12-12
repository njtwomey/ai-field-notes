import { type BartInput, type BartResult, bartStudy } from './bart'

/** The BART backfitting sampler on one training set, in the stage worker. */
export function study(input: BartInput, progress: (fraction: number) => void): BartResult {
  return bartStudy(input, progress)
}
