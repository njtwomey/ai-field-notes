/**
 * The weak-supervision pages' worker: LP-LLP runs, the γ search, active-learning runs and curves, and the comparison
 * of LP-LLP against the proportion loss, each composed in `llp.ts` and answered for a `workerStage` with progress.
 */
import { serveStage } from 'omai-render/producer'
import {
  activeCurves,
  activeProblem,
  activeRun,
  gammaSearch,
  llpComparison,
  lpllpRun,
  makeData,
  type ActiveStrategy,
  type Dataset,
  type LlpMethod,
  type Rows,
} from './llp'

export type LlpTask =
  | {
      task: 'lpllp'
      x: Rows
      bags: number[]
      proportions: Rows
      gamma: number
      neighbours: number
      alpha: number
      steps: number
    }
  | { task: 'gamma'; x: Rows; y: number[]; bags: number[]; proportions: Rows; gammas: number[] }
  | {
      task: 'active-run'
      dataset: Dataset
      n: number
      seed: number
      gamma: number
      strategy: ActiveStrategy
      bagSize: number
      queries: number
    }
  | {
      task: 'active-curves'
      dataset: Dataset
      n: number
      seed: number
      gamma: number
      bagSize: number
      queries: number
      repeats: number
    }
  | {
      task: 'compare'
      dataset: Dataset
      n: number
      seed: number
      repeats: number
      bagSizes: number[]
      purities: number[]
      methods: LlpMethod[]
      gamma: number
    }

/** Run a generator to its return value, reporting each yielded share as progress. */
function drain<R>(g: Generator<number, R>, progress: (f: number) => void): R {
  for (;;) {
    const r = g.next()
    if (r.done) return r.value
    progress(r.value)
  }
}

serveStage<LlpTask>(self, (input, progress) => {
  switch (input.task) {
    case 'lpllp':
      return lpllpRun(
        input.x,
        Int32Array.from(input.bags),
        input.proportions,
        { gamma: input.gamma, neighbours: input.neighbours, alpha: input.alpha, tolerance: 0 },
        input.steps,
      )
    case 'gamma':
      return drain(
        gammaSearch(input.x, input.y, Int32Array.from(input.bags), input.proportions, input.gammas),
        progress,
      )
    case 'active-run': {
      const data = makeData(input.dataset, input.n, 0.5, `lab/active/${input.dataset}/${input.seed}`)
      const problem = activeProblem(`lab/active/split/${input.seed}`, data)
      return drain(activeRun(problem, { ...input, seed: String(input.seed) }), progress)
    }
    case 'active-curves': {
      const datasets = Array.from({ length: input.repeats }, (_, r) =>
        makeData(input.dataset, input.n, 0.5, `lab/active-curves/${input.seed}/${r}`),
      )
      return drain(activeCurves(datasets, input), progress)
    }
    case 'compare': {
      const datasets = Array.from({ length: input.repeats }, (_, r) =>
        makeData(input.dataset, input.n, 0.2, `lab/llp/${input.seed}/${r}`),
      )
      return drain(llpComparison(datasets, input), progress)
    }
  }
})
