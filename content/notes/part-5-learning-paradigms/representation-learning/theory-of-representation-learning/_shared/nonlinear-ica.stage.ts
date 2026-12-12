/**
 * The time-contrastive learning run in the site's stage worker: the data, the recoveries and their scores as plain
 * arrays.
 */
import { type TclInput, type TclResult, tclRun } from './nonlinear-ica'

/** Runs {@link tclRun} for the figure. */
export function tcl(input: TclInput, progress: (fraction: number) => void): TclResult {
  return tclRun(input, progress)
}
