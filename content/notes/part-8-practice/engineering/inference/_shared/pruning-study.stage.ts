import { pruningStudy, type PruningInput, type PruningStudy } from './pruning-study'

/** Train, prune and fine-tune in the stage worker. */
export function study(input: PruningInput, progress: (fraction: number) => void): PruningStudy {
  return pruningStudy(input, progress)
}
