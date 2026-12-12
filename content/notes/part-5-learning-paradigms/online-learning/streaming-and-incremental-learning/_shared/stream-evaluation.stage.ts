/**
 * The stage-worker entry of the stream-evaluation figure (`stream-evaluation.ts`): one Hoeffding tree on a drifting
 * stream, with its prequential errors, its holdout error and its true error, as plain arrays.
 */
import { evaluateOnStream, type EvaluationInput, type EvaluationResult } from './stream-evaluation'

/** Prequential, holdout and true errors of a Hoeffding tree on one drifting stream. */
export function streamEvaluation(input: EvaluationInput, progress: (fraction: number) => void): EvaluationResult {
  return evaluateOnStream(input, progress)
}
