/** The β-VAE sweep in the site's stage worker: plain arrays in and out. */
import { betaStudy, type BetaStudyInput, type BetaStudyResult } from './beta-vae-study'

/** Runs {@link betaStudy} for the figure. */
export function sweep(input: BetaStudyInput, progress: (fraction: number) => void): BetaStudyResult {
  return betaStudy(input, progress)
}
