import { type AugmentationInput, type AugmentationResult, augmentationStudy } from './augmentation-study'

/** Worker entry: instance-discrimination accuracy of the two fixed encoders across colour-jitter strengths. */
export function augmentationShortcuts(
  input: AugmentationInput,
  progress?: (fraction: number) => void,
): AugmentationResult {
  return augmentationStudy(input, progress)
}
