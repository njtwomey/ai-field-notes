/**
 * Burrau's problem in the site's stage worker: both copies integrated by Dormand–Prince (`runPythagorean`), with the
 * time the run took.
 */
import { runPythagorean, type PythagoreanRun } from './pythagorean'

/** The run and its wall time in milliseconds. */
export type TimedRun = { run: PythagoreanRun; ms: number }

/** Integrates both copies for the options. */
export function pythagorean(
  input: { tEnd: number; rtol: number; delta: number; softening: number; start: number[] },
  progress: (fraction: number) => void,
): TimedRun {
  const t0 = performance.now()
  const run = runPythagorean(input)
  progress(1)
  return { run, ms: performance.now() - t0 }
}
