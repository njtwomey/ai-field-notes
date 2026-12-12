/** The parity study in the site's stage worker (see `parity.ts`). */
import { type ParityInput, type ParityResult, parityStudy } from './parity'

/** Runs {@link parityStudy} for the figure. */
export function study(input: ParityInput, progress: (fraction: number) => void): ParityResult {
  return parityStudy(input, progress)
}
