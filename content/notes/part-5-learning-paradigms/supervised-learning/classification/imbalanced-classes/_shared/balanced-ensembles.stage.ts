/**
 * The stage-worker entry of the ensemble-methods-for-imbalance figure: a plain random forest against one balanced
 * ensemble on the same imbalanced sample (`balanced-ensembles.ts`), returning plain arrays.
 */
import { type EnsembleStudy, type EnsembleStudyInput, ensembleStudy } from './balanced-ensembles'

/** Both models' test-set summaries, probability surfaces and precision-recall curves. */
export function ensembleRun(input: EnsembleStudyInput, progress: (fraction: number) => void): EnsembleStudy {
  return ensembleStudy(input, progress)
}
