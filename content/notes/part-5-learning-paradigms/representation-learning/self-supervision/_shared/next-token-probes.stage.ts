/**
 * The next-token training and layer probes of the NextTokenBeliefs figure, in the site's stage worker (about 1.4 s at
 * the defaults).
 */
import { type NextTokenInput, type NextTokenResult, nextTokenStudy } from './next-token-probes'

/** One study for the figure's settings, with the progress of training. */
export function nextTokenProbes(input: NextTokenInput, progress: (fraction: number) => void): NextTokenResult {
  return nextTokenStudy(input, progress)
}
