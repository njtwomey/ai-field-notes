import { augmentationStudy, type AugmentationInput, type AugmentationStudy } from './augmentation-run'

/** Train the plain and the augmented network in the stage worker. */
export function study(input: AugmentationInput, progress: (fraction: number) => void): AugmentationStudy {
  return augmentationStudy(input, progress)
}
