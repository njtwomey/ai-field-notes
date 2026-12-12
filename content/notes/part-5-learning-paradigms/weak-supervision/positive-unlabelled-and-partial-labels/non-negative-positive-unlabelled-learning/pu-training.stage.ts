/**
 * The training curves of the NnpuTraining figure, run in the site's stage worker (about a second and a half): uPU,
 * nnPU and the naive fit with unlabelled points as negatives, on the same data and from the same network.
 */
import { type PuTrainingInput, type PuTrainingResult, puTraining } from '../_shared/weak-label-training'

/** The input of {@link puTrainingCurves}, with a tag naming the settings. */
export type PuCurvesInput = PuTrainingInput & { readonly tag: string }

/** The curves, with the tag of the settings they were made with. */
export function puTrainingCurves(
  input: PuCurvesInput,
  progress: (fraction: number) => void,
): PuTrainingResult & { readonly tag: string } {
  return { tag: input.tag, ...puTraining(input, progress) }
}
