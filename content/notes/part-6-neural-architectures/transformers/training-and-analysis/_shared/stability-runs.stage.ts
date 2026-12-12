/** The instability study in the site's stage worker (see `stability-runs.ts`). */
import { compareStability, type StabilityInput, type StabilityResult } from './stability-runs'

/** Runs {@link compareStability} for the figure. */
export function stability(input: StabilityInput, progress: (fraction: number) => void): StabilityResult {
  return compareStability(input, progress)
}
