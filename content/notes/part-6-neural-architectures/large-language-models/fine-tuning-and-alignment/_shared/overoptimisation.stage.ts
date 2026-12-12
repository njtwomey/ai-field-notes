/** Worker stage of the ensemble over-optimisation figure: fit the M proxy reward models and score the pool. */
import { ensembleStudy, type EnsembleInput, type EnsembleStudy } from './overoptimisation.ts'

/** Fit the ensemble and score the pool with every member. */
export function ensemble(input: EnsembleInput, progress: (fraction: number) => void): EnsembleStudy {
  const study = ensembleStudy(input)
  progress(1)
  return study
}
