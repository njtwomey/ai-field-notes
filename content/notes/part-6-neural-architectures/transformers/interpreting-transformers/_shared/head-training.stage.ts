/**
 * The two-head model of attention-head-analysis in the site's stage worker: train it and return the heads' patterns as
 * plain arrays.
 */
import { type HeadTrainingInput, type HeadTrainingResult, trainHeads } from './head-training'

/** Runs {@link trainHeads} for the figure. */
export function heads(input: HeadTrainingInput, progress: (fraction: number) => void): HeadTrainingResult {
  return trainHeads(input, progress)
}
