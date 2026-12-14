/**
 * The learner-model studies of the zero-inflated learner model specimens, run in ./learner.worker: one comparison of
 * IRT, the linear KTM and IRT-ZILM on simulated students (./learner-models, on omai-engine's L-BFGS and autodiff),
 * and a sweep of that comparison over the zero-inflation rate.
 */
import { pearson } from 'omai-engine/stats'
import {
  learnerModelRun,
  learnerResponses,
  type LearnerData,
  type LearnerModelKind,
  type LearnerModelResult,
} from './learner-models'

export interface Learners {
  readonly students: number
  readonly items: number
  readonly attempts: number
  readonly spread: number
  readonly seed: number
}

export interface Inflation {
  readonly dyslexia: number
  readonly dyscalculia: number
  readonly spd: number
}

export type LearnerJob =
  | {
      readonly kind: 'run'
      readonly data: Learners
      readonly inflation: Inflation
      readonly baseRate: number
      readonly maxSteps: number
    }
  | {
      readonly kind: 'sweep'
      readonly data: Learners
      readonly rates: readonly number[]
      readonly baseRate: number
      readonly maxSteps: number
    }

export interface LearnerRunResult {
  readonly truth: {
    readonly ability: Float64Array
    readonly difficulty: Float64Array
    readonly conditionCount: Int32Array
  }
  readonly results: LearnerModelResult[]
}

export interface SweepPoint {
  readonly rate: number
  /** The share of observed responses that are structural zeros, for students with and without a condition. */
  readonly structuralShare: { readonly with: number; readonly without: number }
  readonly models: {
    readonly model: LearnerModelKind
    readonly equity: LearnerModelResult['equity']
    /** Pearson's r between the estimated and the true abilities. */
    readonly abilityR: number
    readonly testNll: number
  }[]
}

export interface LearnerSweepResult {
  readonly points: SweepPoint[]
}

const dataOf = (d: Learners, inflation: Inflation, baseRate: number): LearnerData =>
  learnerResponses(d.seed, {
    students: d.students,
    items: d.items,
    attempts: Math.min(d.attempts, d.items),
    difficultySpread: d.spread,
    inflation,
    baseRate,
  })

function structuralShare(data: LearnerData) {
  const count = { with: 0, without: 0 }
  const zeros = { with: 0, without: 0 }
  data.responses.forEach((v, k) => {
    if (!Number.isFinite(v)) return
    const side = (data.conditionCount[Math.floor(k / data.items)] ?? 0) > 0 ? 'with' : 'without'
    count[side]++
    zeros[side] += data.structural[k] ?? 0
  })
  return { with: zeros.with / Math.max(1, count.with), without: zeros.without / Math.max(1, count.without) }
}

/** One comparison of the three models. */
export function learnerRun(job: Extract<LearnerJob, { kind: 'run' }>, progress: (f: number) => void): LearnerRunResult {
  const data = dataOf(job.data, job.inflation, job.baseRate)
  progress(0.1)
  const run = learnerModelRun(data, { seed: job.data.seed, maxSteps: job.maxSteps })
  progress(1)
  return {
    truth: { ability: data.ability, difficulty: data.difficulty, conditionCount: data.conditionCount },
    results: run.results,
  }
}

/** The comparison at every rate (every condition's rate on a fully unsuitable item set to r; same students). */
export function learnerSweep(
  job: Extract<LearnerJob, { kind: 'sweep' }>,
  progress: (f: number) => void,
): LearnerSweepResult {
  const points: SweepPoint[] = job.rates.map((rate, j) => {
    const data = dataOf(job.data, { dyslexia: rate, dyscalculia: rate, spd: rate }, job.baseRate)
    const run = learnerModelRun(data, { seed: job.data.seed, maxSteps: job.maxSteps })
    progress((j + 1) / job.rates.length)
    return {
      rate,
      structuralShare: structuralShare(data),
      models: run.results.map((r) => ({
        model: r.model,
        equity: r.equity,
        abilityR: pearson(r.fit.ability, data.ability).statistic,
        testNll: r.test.nll,
      })),
    }
  })
  return { points }
}
