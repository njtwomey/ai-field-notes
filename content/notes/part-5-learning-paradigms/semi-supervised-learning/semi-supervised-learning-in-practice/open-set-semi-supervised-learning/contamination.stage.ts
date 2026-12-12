/**
 * The contamination curve of the OpenSetContamination figure, run in the site's stage worker (over a second on the
 * main thread): the exact error of semi-supervised EM on all and on filtered unlabelled points for each share ρ.
 */
import { contaminationCurve } from './open-set-study'

/** The input of {@link contamination}. */
export interface ContaminationInput {
  readonly seed: number
  readonly perClass: number
  readonly alpha: number
  readonly unseenMean: number
}

/** The curve for one setting, with the setting it was made with. */
export function contamination(input: ContaminationInput): {
  readonly input: ContaminationInput
  readonly rows: ReturnType<typeof contaminationCurve>
} {
  return { input, rows: contaminationCurve(input.seed, input.perClass, input.alpha, input.unseenMean) }
}
