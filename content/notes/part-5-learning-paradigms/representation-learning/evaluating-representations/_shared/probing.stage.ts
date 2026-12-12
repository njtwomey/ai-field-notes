/**
 * The probing study in the site's stage worker: probe the property and its control task at every capacity and return
 * the accuracies and codelengths as plain arrays.
 */
import { type ProbingInput, type ProbingResult, probingStudy } from './probing'

/** Runs {@link probingStudy} for the figure. */
export function probing(input: ProbingInput, progress: (fraction: number) => void): ProbingResult {
  return probingStudy(input, progress)
}
