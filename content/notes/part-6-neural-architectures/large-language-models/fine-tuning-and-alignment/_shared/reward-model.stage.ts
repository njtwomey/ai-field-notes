/** Worker stage of the reward-overoptimisation figure: the proxy fit and the best-of-n study. */
import { overoptimisationStudy, type OveroptimisationStudy } from './reward-model.ts'

/** Input of {@link overoptimisation}. */
export interface OveroptimisationInput {
  readonly proxy: 'linear' | 'quadratic'
  readonly comparisons: number
  readonly temperature: number
  readonly seed: number
}

/** Fit the proxy reward model and trace best-of-n. */
export function overoptimisation(
  input: OveroptimisationInput,
  progress: (fraction: number) => void,
): OveroptimisationStudy {
  const study = overoptimisationStudy(input)
  progress(1)
  return study
}
