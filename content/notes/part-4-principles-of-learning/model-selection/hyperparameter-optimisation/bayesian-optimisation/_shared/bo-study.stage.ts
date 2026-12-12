/**
 * The seeded Bayesian optimisation studies behind `SvmSearchStudy` and `UcbRegretStudy`, in the site's stage worker,
 * composed from omai-engine's `bayesianOptimisationAlgorithm`: many runs of the loop from seeds 1 to S, reduced to the
 * curves the figures draw (plain arrays, so they cross to the page).
 */

import { keyFromPath } from 'omai-engine/random'
import { sample } from 'omai-engine/space'
import { iterate, type Algorithm } from 'omai-engine/trace'
import { bayesianOptimisationAlgorithm } from 'omai-engine/tune'
import { FORRESTER_BOX, FORRESTER_KERNEL, FORRESTER_MIN, forresterObjective } from '../../_shared/forrester'
import { SVM_HI, SVM_LO, SVM_SPACE, svmError, svmNoisyError } from '../../_shared/svmSurface'

/** The last state of a run of `steps` steps after the initial design. */
function lastState<S>(alg: Algorithm<S>, steps: number, seed: string, s: number): S {
  let last: S | undefined
  for (const { state } of iterate(alg, { maxSteps: steps, key: keyFromPath(0, seed, s) })) last = state
  if (last === undefined) throw new Error('bo-study: the run produced no state')
  return last
}

export interface SvmStudyInput {
  readonly seeds: number
  readonly budget: number
  readonly noise: number
  readonly init: number
}

/** Both arms as a search returns them: arm by seed by evaluation, and their means over the seeds. */
export interface SvmStudy {
  /** The true error of the configuration with the best observed score so far. */
  readonly truth: number[][][]
  /** The best observed score so far, as the search reports it. */
  readonly observed: number[][][]
  readonly meanTruth: number[][]
  readonly meanObserved: number[][]
}

/** The running incumbent of observed scores, with the true error of the configuration that holds it. */
function returned(observed: readonly number[], truth: readonly number[]) {
  const o: number[] = []
  const t: number[] = []
  let best = 0
  observed.forEach((v, n) => {
    if (v < observed[best]) best = n
    o.push(observed[best])
    t.push(truth[best])
  })
  return { o, t }
}

/**
 * Gaussian-process expected improvement (from `init` scrambled Sobol' points) against random search (every evaluation
 * uniform on the box) on the SVM tuning surface, from seeds 1 to S, with optional Gaussian evaluation noise.
 */
export function svmSearchStudy(input: SvmStudyInput, progress: (fraction: number) => void): SvmStudy {
  const noisy = svmNoisyError(input.noise)
  const truth: number[][][] = [[], []]
  const observed: number[][][] = [[], []]
  for (let s = 1; s <= input.seeds; s++) {
    const alg = bayesianOptimisationAlgorithm(
      (x, key) => noisy(x[0], x[1], key),
      { lo: [...SVM_LO], hi: [...SVM_HI] },
      {
        init: input.init,
      },
    )
    const last = lastState(alg, input.budget - input.init, 'svm-study/ei', s)
    const ei = returned(
      last.y,
      last.x.map((p) => svmError(p[0], p[1])),
    )
    truth[0].push(ei.t)
    observed[0].push(ei.o)
    const points = Array.from({ length: input.budget }, (_, k) => {
      const p = sample(SVM_SPACE, keyFromPath(0, 'svm-study/random', s, 'trial', k)) as Record<string, number>
      return [p.logC, p.logGamma] as const
    })
    const rs = returned(
      points.map(([c, g], k) => noisy(c, g, keyFromPath(0, 'svm-study/random', s, 'noise', k))),
      points.map(([c, g]) => svmError(c, g)),
    )
    truth[1].push(rs.t)
    observed[1].push(rs.o)
    progress(s / input.seeds)
  }
  const mean = (runs: number[][]) => runs[0].map((_, n) => runs.reduce((sum, r) => sum + r[n], 0) / runs.length)
  return { truth, observed, meanTruth: truth.map(mean), meanObserved: observed.map(mean) }
}

export interface UcbStudyInput {
  readonly seeds: number
  readonly iterations: number
  readonly init: number
  readonly betas: readonly (number | 'srinivas')[]
  /** A run whose best value stays above this never found the global well. */
  readonly stuck: number
}

export interface UcbStudy {
  /** Cumulative regret of the evaluations after the design, arm by seed by evaluation. */
  readonly regret: number[][][]
  /** Its mean over the seeds, arm by evaluation. */
  readonly mean: number[][]
  /** Runs per arm whose best value stays above the stuck threshold. */
  readonly stuck: number[]
}

/**
 * GP-UCB on the Forrester function (the chapter's fixed kernel, an `init`-point scrambled Sobol' design) for each
 * exploration weight, from seeds 1 to S: the cumulative regret Σ (f(λₜ) − min f) of the evaluations after the design.
 */
export function ucbRegretStudy(input: UcbStudyInput, progress: (fraction: number) => void): UcbStudy {
  const regret: number[][][] = []
  const stuck: number[] = []
  input.betas.forEach((beta, a) => {
    const runs: number[][] = []
    let count = 0
    for (let s = 1; s <= input.seeds; s++) {
      const alg = bayesianOptimisationAlgorithm(forresterObjective, FORRESTER_BOX, {
        acquisition: 'ucb',
        beta,
        init: input.init,
        grid: 201,
        kernel: FORRESTER_KERNEL,
      })
      const last = lastState(alg, input.iterations, 'ucb-study', s)
      let total = 0
      runs.push(last.y.slice(input.init).map((v) => (total += v - FORRESTER_MIN)))
      if (last.best > input.stuck) count += 1
      progress((a * input.seeds + s) / (input.betas.length * input.seeds))
    }
    regret.push(runs)
    stuck.push(count)
  })
  const mean = regret.map((runs) => runs[0].map((_, i) => runs.reduce((sum, r) => sum + r[i], 0) / runs.length))
  return { regret, mean, stuck }
}
