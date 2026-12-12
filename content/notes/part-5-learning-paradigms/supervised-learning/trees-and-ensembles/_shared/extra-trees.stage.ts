import { biasVarianceStudy, type EtInput, type EtResult } from './extra-trees'

/** A random forest and extra-trees refitted to many training sets, in the stage worker. */
export function study(input: EtInput, progress: (fraction: number) => void): EtResult {
  return biasVarianceStudy(input, progress)
}
