/**
 * The WeakToStrong figure's study, run in the site's stage worker (about a second): the weak supervisor, the eigenmap and
 * the naive, confident and ceiling students for every number of eigenmap coordinates.
 */
import { type WeakToStrongInput, type WeakToStrongResult, weakToStrong } from '../_shared/weak-to-strong'

/** The study, tagged with the settings it was run with. */
export function weakToStrongStage(input: WeakToStrongInput & { readonly tag: string }): WeakToStrongResult {
  return weakToStrong(input, input.tag)
}
