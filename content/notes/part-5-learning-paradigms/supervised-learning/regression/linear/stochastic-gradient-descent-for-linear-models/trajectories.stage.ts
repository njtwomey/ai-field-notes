import { sgdStudy, type SgdStudy } from '../_shared/diabetes'

/** The SGD runs of the SGD-for-linear-models note, in the stage worker (about 1.5 s on the engine). */
export function trajectories(_input: undefined, progress: (fraction: number) => void): SgdStudy {
  return sgdStudy(progress)
}
