/**
 * The training curves of the ComplementaryTraining figure, run in the site's stage worker (about two seconds): one
 * network trained with ordinary labels, with the unbiased complementary-label risk and with its gradient-ascent
 * correction.
 */
import {
  type ComplementaryInput,
  type ComplementaryResult,
  complementaryTraining,
} from '../_shared/weak-label-training'

/** The input of {@link complementaryCurves}, with a tag naming the settings. */
export type ComplementaryCurvesInput = ComplementaryInput & { readonly tag: string }

/** The curves, with the tag of the settings they were made with. */
export function complementaryCurves(
  input: ComplementaryCurvesInput,
  progress: (fraction: number) => void,
): ComplementaryResult & { readonly tag: string } {
  return { tag: input.tag, ...complementaryTraining(input, progress) }
}
