import { type ShapInput, type ShapResult, shapStudy } from './tree-shap'

/** The forest and both kinds of SHAP values, in the stage worker. */
export function study(input: ShapInput, progress: (fraction: number) => void): ShapResult {
  return shapStudy(input, progress)
}
