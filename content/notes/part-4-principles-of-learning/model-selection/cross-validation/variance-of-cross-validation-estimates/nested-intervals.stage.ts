/**
 * The study of NestedIntervals.tsx, run in the stage worker: naive and nested cross-validation intervals (Bates,
 * Hastie and Tibshirani, 2024, Algorithm 1) on the replicate data sets of `problem.ts`, with the conditional error of
 * the model fitted to each. The nested interval is composed from engine calls: omai's shuffled K-fold assignments,
 * fits of the omai learner on the rows outside one or two folds, pointwise squared losses on the folds left out, and
 * the sample means and variances of those losses.
 */
import { normal } from 'omai-engine/dists'
import { kNeighboursRegressor, requireVerb, type Estimator } from 'omai-engine/learn'
import { kFold, splitIndices } from 'omai-engine/learn/model-selection'
import { linearModel } from 'omai-engine/linear'
import { meanSquaredError } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { mean, variance } from 'omai-engine/stats'
import { fromStorage, item, toFlat, type Tensor } from 'omai-engine/tensor'
import { draw, LEARNERS, ROOT, TEST, type Drawn } from './problem'

type Interval = readonly [number, number]

/** One replicate: the two intervals, the conditional error, the standard-error inflation and the bias correction. */
export interface NestedRow {
  readonly naive: Interval
  readonly nested: Interval
  readonly err: number
  readonly inflation: number
  readonly bias: number
}

export interface NestedInput {
  readonly learner: (typeof LEARNERS)[number]
  readonly n: number
  readonly p: number
  readonly folds: number
  readonly repetitions: number
  readonly replicates: number
  readonly level: number
}

/** The rows `rows` of a data set as omai data. */
function subset(data: Drawn, rows: readonly number[]): { x: Tensor; y: Tensor } {
  const x = new Float64Array(rows.length * data.p)
  const y = new Float64Array(rows.length)
  rows.forEach((r, i) => {
    x.set(data.xs.subarray(r * data.p, (r + 1) * data.p), i * data.p)
    y[i] = data.ys[r]
  })
  return { x: fromStorage(x, [rows.length, data.p], 'float64'), y: fromStorage(y, [rows.length], 'float64') }
}

/** The nested cross-validation interval of one data set, with the naive interval and the terms behind them. */
function nestedCvInterval(est: Estimator, data: Drawn, K: number, R: number, level: number, path: (string | number)[]) {
  const n = data.rows
  const a: number[] = []
  const b: number[] = []
  const inner: number[] = []
  const outer: number[] = []
  for (let r = 0; r < R; r++) {
    // The K folds of repetition r: each row's fold, and each fold's rows.
    const members = splitIndices(kFold(K, { shuffle: true }), { n }, keyFromPath(0, ...path, 'folds', r)).map((f) =>
      Array.from(f.test),
    )
    const fold = new Int32Array(n)
    members.forEach((m, f) => m.forEach((i) => (fold[i] = f)))
    /** The squared losses on the rows of each fold in `test` of the model fitted on every fold not in `out`. */
    const lossesOn = (out: readonly number[], test: readonly number[]) => {
      const rows: number[] = []
      for (let i = 0; i < n; i++) if (!out.includes(fold[i])) rows.push(i)
      const predict = requireVerb(est.fit(subset(data, rows)), 'predict', 'nestedCvInterval')
      return test.map((t) => {
        const held = subset(data, members[t])
        const yHat = toFlat(predict(held.x))
        const yTrue = toFlat(held.y)
        return yTrue.map((v, i) => (v - yHat[i]) ** 2)
      })
    }
    // e[j][k]: the losses on fold j of the model that leaves out folds j and k.
    const e: number[][][] = Array.from({ length: K }, () => new Array<number[]>(K))
    for (let j = 0; j < K; j++) for (let k = j + 1; k < K; k++) [e[j][k], e[k][j]] = lossesOn([j, k], [j, k])
    for (let k = 0; k < K; k++) {
      const [eOut] = lossesOn([k], [k])
      const eIn: number[] = []
      for (let j = 0; j < K; j++) if (j !== k) eIn.push(...e[j][k])
      a.push((mean(eIn) - mean(eOut)) ** 2)
      b.push(variance(eOut, { ddof: 1 }) / eOut.length)
      inner.push(...eIn)
      outer.push(...eOut)
    }
  }
  const z = item(normal(0, 1).ppf(0.5 + level / 2))
  const ncv = mean(inner)
  const cv = mean(outer)
  const mseNested = mean(a) - mean(b)
  const seIn = Math.sqrt(variance(inner, { ddof: 1 }) / n)
  // The standard error, clamped between the naive one of the inner losses and √K times it.
  const se = Math.min(Math.max(Math.sqrt(Math.max(0, ((K - 1) / K) * mseNested)), seIn), Math.sqrt(K) * seIn)
  const bias = (1 + (K - 2) / K) * (ncv - cv)
  const estimate = ncv - bias
  const naiveSe = Math.sqrt(variance(outer, { ddof: 1 }) / n)
  return {
    interval: [estimate - z * se, estimate + z * se] as const,
    naive: [cv - z * naiveSe, cv + z * naiveSe] as const,
    inflation: se / seIn,
    bias,
  }
}

/** Run the replicates, reporting each one done. */
export function nestedIntervals(input: NestedInput, progress: (fraction: number) => void): NestedRow[] {
  const { learner, n, p, folds, repetitions, replicates, level } = input
  const test = draw(['test'], TEST, p)
  const est: Estimator =
    learner === 'least squares'
      ? linearModel({ family: 'gaussian', alpha: 0, fitIntercept: false })
      : kNeighboursRegressor({ nNeighbors: 10, algorithm: 'kd-tree' })
  const rows: NestedRow[] = []
  for (let r = 0; r < replicates; r++) {
    const data = draw([r], n, p)
    const nested = nestedCvInterval(est, data, folds, repetitions, level, [ROOT, r, 'nested'])
    const predict = requireVerb(est.fit(data), 'predict', 'NestedIntervals')
    rows.push({
      naive: nested.naive,
      nested: nested.interval,
      err: meanSquaredError(test.y, predict(test.x)).estimate.value,
      inflation: nested.inflation,
      bias: nested.bias,
    })
    progress((r + 1) / replicates)
  }
  return rows
}
