/**
 * The SupervisionMap figure's study, run in the site's stage worker (about a tenth of a second): self-training from a
 * few exact labels, the flipped-label and clean baselines, on one draw of two moons.
 */
import { type SupervisionMapInput, type SupervisionMapResult, supervisionMap } from '../_shared/supervision-map'

/** The study, tagged with the settings it was run with. */
export function supervisionMapStage(input: SupervisionMapInput & { readonly tag: string }): SupervisionMapResult {
  return supervisionMap(input, input.tag)
}
