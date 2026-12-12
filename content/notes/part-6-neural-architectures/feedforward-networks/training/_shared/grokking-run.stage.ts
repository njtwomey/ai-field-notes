import { grokkingRun, type GrokkingInput, type GrokkingRun } from './grokking-run'

/** Train the grokking network in the stage worker. */
export function train(input: GrokkingInput, progress: (fraction: number) => void): GrokkingRun {
  return grokkingRun(input, progress)
}
