/**
 * Learning curves of episode returns on a common grid of environment steps, for the example notes that compare agents
 * over seeds. Each run's episodes are binned by the step at which they ended; a bin's value is the mean return of its
 * episodes, and an empty bin repeats the value before it. The grids of all runs agree, so omai's `aggregateCurves` can
 * average them with bootstrap intervals.
 */
import { aggregateCurves } from 'omai-engine/rl'

/** The returns of one training run: each finished episode's return and the total step count at which it ended. */
export interface Run {
  readonly seed: number
  readonly endSteps: number[]
  readonly returns: number[]
}

/** The centres of `bins` equal bins over [0, steps]. */
export const binCentres = (steps: number, bins: number) =>
  Array.from({ length: bins }, (_, j) => ((j + 0.5) * steps) / bins)

/** One run's binned curve on the grid of `binCentres(steps, bins)` (NaN before its first episode ends). */
export function binnedReturns(run: Run, steps: number, bins: number): number[] {
  const sums = new Array<number>(bins).fill(0)
  const counts = new Array<number>(bins).fill(0)
  run.endSteps.forEach((end, i) => {
    const j = Math.min(bins - 1, Math.floor((end / steps) * bins))
    sums[j] += run.returns[i]
    counts[j] += 1
  })
  const out: number[] = []
  let last = NaN
  for (let j = 0; j < bins; j++) {
    if (counts[j] > 0) last = sums[j] / counts[j]
    out.push(last)
  }
  return out
}

/** The mean curve over runs with a 95% bootstrap interval, from the first bin every run has reached. */
export function meanCurve(runs: readonly Run[], steps: number, bins: number, seed: number) {
  const grid = binCentres(steps, bins)
  const curves = runs.map((r) => binnedReturns(r, steps, bins))
  const first = grid.findIndex((_, j) => curves.every((c) => Number.isFinite(c[j])))
  if (runs.length === 0 || first < 0)
    return { x: [] as number[], value: [] as number[], lower: [] as number[], upper: [] as number[] }
  const x = grid.slice(first)
  const agg = aggregateCurves(
    curves.map((c) => ({ steps: x, values: c.slice(first) })),
    { aggregate: 'mean', reps: 500, seed },
  )
  return { x: [...agg.x], value: [...agg.value], lower: [...agg.lower], upper: [...agg.upper] }
}
