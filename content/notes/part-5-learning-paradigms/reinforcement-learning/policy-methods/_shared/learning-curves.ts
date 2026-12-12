/**
 * Learning curves of episode returns on a common grid of environment steps, for the example notes that compare agents
 * over seeds. Each run's episodes are binned by the step at which they ended (omai `episodeCurve`: a bin's value is the
 * mean return of its episodes, and an empty bin repeats the value before it). The grids of all runs agree, so omai's
 * `aggregateCurves` can average them with bootstrap intervals.
 */
import { aggregateCurves, episodeCurve } from 'omai-engine/rl'

/** The returns of one training run: each finished episode's return and the total step count at which it ended. */
export interface Run {
  readonly seed: number
  readonly endSteps: number[]
  readonly returns: number[]
}

/** The mean curve over runs with a 95% bootstrap interval, from the first bin every run has reached. */
export function meanCurve(runs: readonly Run[], steps: number, bins: number, seed: number) {
  if (runs.length === 0)
    return { x: [] as number[], value: [] as number[], lower: [] as number[], upper: [] as number[] }
  const binned = runs.map((r) => episodeCurve(r.endSteps, r.returns, { steps, bins }))
  const grid = binned[0].x
  const curves = binned.map((c) => c.values)
  const first = grid.findIndex((_, j) => curves.every((c) => Number.isFinite(c[j])))
  if (first < 0) return { x: [] as number[], value: [] as number[], lower: [] as number[], upper: [] as number[] }
  const x = grid.slice(first)
  const agg = aggregateCurves(
    curves.map((c) => ({ steps: x, values: c.slice(first) })),
    { aggregate: 'mean', reps: 500, seed },
  )
  return { x: [...agg.x], value: [...agg.value], lower: [...agg.lower], upper: [...agg.upper] }
}
