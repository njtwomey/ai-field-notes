/**
 * The masked-language-model training of the MaskAndPredict figure, in the site's stage worker (about 1.5 s at the
 * defaults).
 */
import { type MaskInput, type MaskResult, maskPredictStudy } from './mask-predict'

/** One training run for the figure's settings, with every masked query predicted. */
export function maskPredict(input: MaskInput, progress: (fraction: number) => void): MaskResult {
  return maskPredictStudy(input, progress)
}
