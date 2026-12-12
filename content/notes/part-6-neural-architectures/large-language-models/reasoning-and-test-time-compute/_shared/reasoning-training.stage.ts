/**
 * The length-growth run of the training-reasoning-models figure in the site's stage worker. Plain objects in and out.
 */
import { type LengthTrainingInput, type LengthTrainingRun, lengthTraining } from './reasoning-training.ts'

/** Runs {@link lengthTraining} for the figure. */
export function training(input: LengthTrainingInput, progress: (fraction: number) => void): LengthTrainingRun {
  return lengthTraining(input, progress)
}
