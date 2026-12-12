/**
 * The Fibonacci model of logit-lens in the site's stage worker: train it and its tuned lens, and return what both lenses
 * read as plain arrays.
 */
import { type LensInput, type LensStudy, lensStudy } from './lens'

/** Runs {@link lensStudy} for the figure. */
export function lens(input: LensInput, progress: (fraction: number) => void): LensStudy {
  return lensStudy(input, progress)
}
