import { type ObliqueInput, type ObliqueResult, obliqueStudy } from './oblique'

/** The axis-aligned, oblique and soft trees on one draw of the rotated data, in the stage worker. */
export function study(input: ObliqueInput, progress: (fraction: number) => void): ObliqueResult {
  return obliqueStudy(input, progress)
}
