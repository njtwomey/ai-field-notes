import { gradientBoostingRegressor } from 'omai-engine/ensembles'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { stagedRaw } from '../_shared/staged'

export const N_TRAIN = 80
const N_TEST = 400
export const NOISE = 0.3
export const M_MAX = 300
export const GRID = toFlat(linspace(0, 10, 201))
export const truth = (x: number) => Math.sin(x) + 0.4 * Math.sin(3 * x)

/** Noisy draws from the curve: x uniform on [0, 10], y = truth(x) plus Gaussian noise of sd NOISE. */
export function sample(n: number, seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  const x = Array.from({ length: n }, () => 10 * item(g.uniform([])))
  return { x, y: x.map((v) => truth(v) + NOISE * item(g.normal([]))) }
}

export type StagesInput = { rate: number; depth: number }

export type StagesResult = {
  /** The model on GRID after each stage, stage 0 (the mean of y) first. */
  grid: number[][]
  trainLoss: number[]
  testLoss: number[]
  stages: number[]
}

/** omai's gradient boosting with squared loss, M_MAX stages, read back stage by stage on the grid and both data sets. */
export function boost({ rate, depth }: StagesInput, progress: (f: number) => void = () => {}): StagesResult {
  const train = sample(N_TRAIN, 11)
  const test = sample(N_TEST, 12)
  const model = gradientBoostingRegressor({ nEstimators: M_MAX, learningRate: rate, maxDepth: depth }).fit({
    x: train.x.map((v) => [v]),
    y: train.y,
  })
  progress(0.8)
  // Raw predictions after each stage, the constant start (the mean of y) as stage 0.
  const staged = (x: number[]) =>
    stagedRaw(
      model.params,
      x.map((v) => [v]),
    ).map((f) => Array.from(f))
  const mse = (pred: number[], y: number[]) => pred.reduce((a, p, i) => a + (y[i] - p) ** 2, 0) / y.length
  const trainLoss = staged(train.x).map((p) => mse(p, train.y))
  const testLoss = staged(test.x).map((p) => mse(p, test.y))
  return { grid: staged(GRID), trainLoss, testLoss, stages: trainLoss.map((_, m) => m) }
}
