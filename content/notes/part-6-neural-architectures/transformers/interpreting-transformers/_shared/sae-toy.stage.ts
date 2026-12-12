/**
 * The sparse autoencoder on planted features in the site's stage worker: train it and return the dictionaries and
 * scores as plain arrays.
 */
import { type SaeInput, type SaeResult, saeRun } from './sae-toy'

/** Runs {@link saeRun} for the figure. */
export function sae(input: SaeInput, progress: (fraction: number) => void): SaeResult {
  return saeRun(input, progress)
}
