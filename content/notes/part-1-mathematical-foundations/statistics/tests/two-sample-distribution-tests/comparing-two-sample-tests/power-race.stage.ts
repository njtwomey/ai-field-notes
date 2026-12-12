/**
 * The experiments behind `PowerRace`, run in the site's stage worker: each draws a fresh pair of samples and runs all
 * six two-sample tests on it.
 */

import { Generator, keyFromPath } from 'omai-engine/random'
import { allPValues, oneDimensionalPair, type OneDTest, type ShiftKind } from '../_shared/twoSample'

/** The simulation's settings. */
export interface RaceInput {
  readonly seed: number
  readonly reps: number
  readonly n: number
  readonly kind: ShiftKind
  readonly delta: number
  readonly resamples: number
}

/** One experiment: the two samples and every test's p-value on them. */
export interface Experiment {
  readonly x: number[]
  readonly y: number[]
  readonly p: Record<OneDTest, number>
}

/**
 * Every experiment of a run, in order. Experiment r draws its samples from the stream (seed, 'experiment', r) and
 * its permutations from (seed, 'tests', r), so a longer run keeps the experiments of a shorter one.
 *
 * @param input - The seed, the number of experiments, the sample size, the alternative and the permutations per test.
 * @param progress - Called with the share of experiments done.
 * @returns The experiments.
 */
export function powerRace(input: RaceInput, progress: (fraction: number) => void): Experiment[] {
  const { seed, reps, n, kind, delta, resamples } = input
  return Array.from({ length: reps }, (_, r) => {
    const pair = oneDimensionalPair(new Generator(keyFromPath(0, seed, 'experiment', r)), n, n, kind, delta)
    const p = allPValues(new Generator(keyFromPath(0, seed, 'tests', r)), pair.x, pair.y, resamples)
    progress((r + 1) / reps)
    return { x: pair.x, y: pair.y, p }
  })
}
