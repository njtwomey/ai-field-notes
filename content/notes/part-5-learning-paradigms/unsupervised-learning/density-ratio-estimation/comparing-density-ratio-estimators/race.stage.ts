/** The estimator race of `EstimatorRace.tsx`, run in the stage worker: about a second of fitting per setting. */
import type { Shift } from '../_shared/ratio'
import { raceFrames } from './race'

export interface RaceInput {
  readonly seed: number
  readonly shift: Shift
  readonly sigma: number
  readonly xs: readonly number[]
}

export type RaceFrame = ReturnType<typeof raceFrames>[number]

export function race(input: RaceInput, progress: (fraction: number) => void): RaceFrame[] {
  const frames = raceFrames(input.seed, input.shift, input.sigma, input.xs)
  progress(1)
  return frames
}
