import { rotationStudy, type RotationInput, type RotationStudy } from './rotation-study'

/** Train the plain and the rotation-augmented network in the stage worker. */
export function study(input: RotationInput, progress: (fraction: number) => void): RotationStudy {
  return rotationStudy(input, progress)
}
