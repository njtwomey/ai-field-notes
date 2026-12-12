/**
 * The dimensional-collapse run in the site's stage worker: train the linear encoder on one objective and return the
 * recorded spectra as plain arrays.
 */
import { type CollapseInput, type CollapseResult, collapseRun } from './collapse'

/** Runs {@link collapseRun} for the figure. */
export function collapse(input: CollapseInput, progress: (fraction: number) => void): CollapseResult {
  return collapseRun(input, progress)
}
