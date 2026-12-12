/**
 * The sweep behind `KernelApproximation`, run in the site's stage worker: Gram-matrix error and test error of three
 * kernel approximations against the number of features.
 */
import { type Problem, type Sweep, sweep } from '../_shared/kernelApproximation'

/**
 * Every method and feature count of the sweep, averaged over independent draws.
 *
 * @param input - The data and kernel ridge settings.
 * @param progress - Called with the share of the sweep done.
 * @returns Mean relative Gram error and mean test RMSE per method and feature count, and the exact fit's test RMSE.
 */
export function approximationSweep(input: Problem, progress: (fraction: number) => void): Sweep {
  return sweep(input, progress)
}
