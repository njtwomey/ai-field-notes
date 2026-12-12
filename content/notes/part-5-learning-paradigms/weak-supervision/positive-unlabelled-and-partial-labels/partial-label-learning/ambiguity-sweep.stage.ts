/**
 * The ambiguity sweep of the AmbiguitySweep figure, run in the site's stage worker: linear softmax models fitted by
 * the naive loss, CLPL and PRODEN to candidate sets of every ambiguity degree on the grid.
 */
import { type PartialLabelInput, type PartialLabelResult, partialLabelSweep } from '../_shared/weak-label-training'

/** The input of {@link ambiguitySweep}, with a tag naming the settings. */
export type AmbiguitySweepInput = PartialLabelInput & { readonly tag: string }

/** The sweep, with the tag of the settings it was made with. */
export function ambiguitySweep(
  input: AmbiguitySweepInput,
  progress: (fraction: number) => void,
): PartialLabelResult & { readonly tag: string } {
  return { tag: input.tag, ...partialLabelSweep(input, progress) }
}
