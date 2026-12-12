/**
 * The representation-geometry run in the site's stage worker: train the encoder on one objective and return the
 * recorded measures as plain arrays.
 */
import { type GeometryInput, type GeometryResult, geometryRun } from './embedding-geometry'

/** Runs {@link geometryRun} for the figure. */
export function geometry(input: GeometryInput, progress: (fraction: number) => void): GeometryResult {
  return geometryRun(input, progress)
}
