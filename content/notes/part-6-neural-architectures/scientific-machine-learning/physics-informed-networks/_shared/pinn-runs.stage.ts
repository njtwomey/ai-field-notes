/**
 * Worker stages of the physics-informed figures that train in the stage worker: one run of the heat or Burgers problem
 * (every snapshot kept, so the player can scrub the training), and the heat equation solved once per collocation
 * count. Inputs and results are plain data.
 */
import { burgersProblem, heatProblem, pinnVariantRun, type PinnSnapshot, type PinnVariantOptions } from './pinn.ts'

/** Every snapshot a run yields, its final (returned) one included. */
function collect(run: Generator<PinnSnapshot, PinnSnapshot>, each: (s: PinnSnapshot) => void): PinnSnapshot[] {
  const snapshots: PinnSnapshot[] = []
  for (;;) {
    const next = run.next()
    snapshots.push(next.value)
    each(next.value)
    if (next.done) return snapshots
  }
}

/** One run: the problem, its coefficient and the training options. */
export type PinnRunInput = {
  problem: 'heat' | 'burgers'
  coefficient: number
  options: PinnVariantOptions
}

/** Every snapshot of one run, reporting the share of steps taken as progress. */
export function pinnRun(input: PinnRunInput, progress: (fraction: number) => void): PinnSnapshot[] {
  const problem = input.problem === 'heat' ? heatProblem(input.coefficient) : burgersProblem(input.coefficient)
  const total = Math.max(1, (input.options.adamSteps ?? 1000) + (input.options.lbfgsSteps ?? 300))
  return collect(pinnVariantRun(problem, input.options), (s) => progress(Math.min(1, s.done / total)))
}

/** One point of the collocation sweep. */
export type SweepPoint = { count: number; error: number; atPoints: number; onGrid: number }

/** The heat equation solved once per collocation count, with the same seed and condition points. */
export function collocationSweep(
  input: { kappa: number; counts: number[]; options: PinnVariantOptions },
  progress: (fraction: number) => void,
): SweepPoint[] {
  return input.counts.map((count, i) => {
    const snapshots = collect(
      pinnVariantRun(heatProblem(input.kappa), { ...input.options, collocation: count }),
      () => {},
    )
    progress((i + 1) / input.counts.length)
    const last = snapshots[snapshots.length - 1]
    const onGrid = last.residual.reduce((m, r) => m + r * r, 0) / Math.max(1, last.residual.length)
    return { count, error: last.error2.at(-1) ?? NaN, atPoints: last.termLoss.residual.at(-1) ?? NaN, onGrid }
  })
}
