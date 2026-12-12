/**
 * The glass-box figure's study, in the stage worker: sparse logistic regressions, small trees and two black boxes on
 * the breast cancer data (`glassBoxStudy` in `_shared/glass-box-study`).
 */
import { type GlassBoxOptions, type GlassBoxStudy, glassBoxStudy } from '../_shared/glass-box-study'

export type GlassBoxInput = GlassBoxOptions

/** Fit every model and score it on the test rows. */
export function runGlassBox(input: GlassBoxInput, progress: (fraction: number) => void): GlassBoxStudy {
  return glassBoxStudy(input, progress)
}
