/**
 * The toy model of superposition in the site's stage worker: train from a few restarts and return the geometry as
 * plain arrays.
 */
import { type SuperpositionInput, type SuperpositionResult, superpositionRun } from './superposition'

/** Runs {@link superpositionRun} for the figure. */
export function superposition(input: SuperpositionInput, progress: (fraction: number) => void): SuperpositionResult {
  return superpositionRun(input, progress)
}
