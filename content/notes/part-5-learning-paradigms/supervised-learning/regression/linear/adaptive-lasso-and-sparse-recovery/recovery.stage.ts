import { recoveryStudy, type Recovery, type RecoveryInput } from '../_shared/adaptiveLasso'

/** The sparse-recovery study of the adaptive-lasso note, run in the stage worker (about 0.5 s at 50 draws). */
export function recovery(input: RecoveryInput, progress: (fraction: number) => void): Recovery {
  return recoveryStudy(input, progress)
}
