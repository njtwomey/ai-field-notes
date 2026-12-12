import { familyStudy, type FamilyInput, type FamilyStudy } from './augmentation-families'

/** Worker entry: train the network at every strength of one augmentation family and measure its label changes. */
export function augmentationFamilies(input: FamilyInput, progress?: (fraction: number) => void): FamilyStudy {
  return familyStudy(input, progress)
}
