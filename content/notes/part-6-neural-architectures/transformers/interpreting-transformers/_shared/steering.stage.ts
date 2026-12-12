/**
 * The steering sweep in the site's stage worker: read the steering vector from the planted induction model and sweep
 * its scale, returning plain arrays.
 */
import { type SteeringInput, type SteeringResult, steeringStudy } from './steering'

/** Runs {@link steeringStudy} for the figure. */
export function steering(input: SteeringInput, progress: (fraction: number) => void): SteeringResult {
  return steeringStudy(input, progress)
}
