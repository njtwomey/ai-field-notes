/** The coordinate check in the site's stage worker (see `mup.ts`). */
import { coordinateCheck, type CoordinateCheckInput, type CoordinateCheckResult } from './mup'

/** Runs {@link coordinateCheck} for the figure. */
export function check(input: CoordinateCheckInput, progress: (fraction: number) => void): CoordinateCheckResult {
  return coordinateCheck(input, progress)
}
