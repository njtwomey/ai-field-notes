/** The learned-position study in the site's stage worker (see `learned-positions.ts`). */
import { type LearnedPositionInput, type LearnedPositionResult, trainLearnedPositions } from './learned-positions'

/** Runs {@link trainLearnedPositions} for the figure. */
export function learnedPositions(
  input: LearnedPositionInput,
  progress: (fraction: number) => void,
): LearnedPositionResult {
  return trainLearnedPositions(input, progress)
}
