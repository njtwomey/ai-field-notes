/**
 * The stage-worker entry of the online-ensemble figure: four stream learners run in lockstep over one drifting stream
 * (`online-ensembles.ts`), returning plain arrays.
 */
import { type EnsembleInput, type EnsembleResult, runEnsembles } from './online-ensembles'

/** Prequential 0/1 records of a single Hoeffding tree, online bagging, online boosting and ADWIN bagging. */
export function ensembleRuns(input: EnsembleInput, progress: (fraction: number) => void): EnsembleResult {
  return runEnsembles(input, progress)
}
