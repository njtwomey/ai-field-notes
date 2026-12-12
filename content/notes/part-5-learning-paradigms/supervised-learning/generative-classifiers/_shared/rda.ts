/**
 * The regularised discriminant analysis figure's study: three Gaussian classes in the plane with unequal covariances,
 * a small seeded training sample, omai's discriminant analysis fitted over a grid of Friedman's two parameters (`mix`
 * is α, `shrinkage` is γ), its stratified cross-validated error and its error on fresh test points at every grid
 * cell, and the decision regions of one fit.
 */
import { gaussianClasses } from 'omai-engine/datasets'
import { discriminantAnalysis } from 'omai-engine/learn'
import { crossValidate, stratifiedKFold } from 'omai-engine/learn/model-selection'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** The grid of α (mix towards the class covariance) and γ (shrinkage towards a scaled identity). */
export const RDA_GRID = Array.from({ length: 11 }, (_, i) => i / 10)

const MEANS = [
  [-1.5, -0.5],
  [1.5, -0.5],
  [0, 1.8],
]
const COVARIANCES = [
  [
    [1.2, 0.7],
    [0.7, 0.8],
  ],
  [
    [0.4, -0.2],
    [-0.2, 1.0],
  ],
  [
    [1.5, 0],
    [0, 0.25],
  ],
]
const N_TEST = 1000
const FOLDS = 5

export interface Labelled {
  readonly x: number[][]
  readonly y: number[]
}

export interface RdaStudy {
  readonly train: Labelled
  /** Cross-validated error, `[γ index][α index]` (rows bottom-up along γ). */
  readonly cv: number[][]
  /** Error on fresh test points, `[γ index][α index]`. */
  readonly test: number[][]
  /** The Bayes error of the true model (Monte Carlo). */
  readonly bayes: number
}

/** The RDA estimator at (α, γ): one covariance per class, mixed with the pooled one by α and shrunk by γ. */
export const rda = (alpha: number, gamma: number) =>
  discriminantAnalysis({ covariance: 'class', mix: alpha, shrinkage: gamma, unbiased: true })

const sampleOf = (n: number, seed: number, part: number) => {
  const g = gaussianClasses(keyFromPath(11, seed, part), { means: MEANS, covariances: COVARIANCES, n: [n, n, n] })
  return {
    data: { x: toArray(g.data.x) as number[][], y: Array.from(toFlat(g.data.y)) },
    bayes: g.truth.bayesError ?? 0,
  }
}

/** n training points per class from sample `seed`, and the CV and test error of RDA over the whole grid. */
export function rdaStudy(n: number, seed: number): RdaStudy {
  const train = sampleOf(n, seed, 0).data
  const fresh = sampleOf(N_TEST, 0, 1)
  const error = (alpha: number, gamma: number) => {
    const p = toFlat(rda(alpha, gamma).fit(train).predict(fresh.data.x))
    return fresh.data.y.filter((c, i) => p[i] !== c).length / fresh.data.y.length
  }
  const cvError = (alpha: number, gamma: number) =>
    1 -
    crossValidate(rda(alpha, gamma), train, {
      cv: stratifiedKFold(FOLDS, { shuffle: true }),
      key: keyFromPath(13, seed),
    }).mean.score
  return {
    train,
    cv: RDA_GRID.map((g) => RDA_GRID.map((a) => cvError(a, g))),
    test: RDA_GRID.map((g) => RDA_GRID.map((a) => error(a, g))),
    bayes: fresh.bayes,
  }
}

/** The grid cell with the smallest value (the first one on ties, scanning γ then α). */
export function bestCell(z: number[][]): { alpha: number; gamma: number; value: number } {
  let best = { alpha: 0, gamma: 0, value: Infinity }
  z.forEach((row, i) =>
    row.forEach((v, j) => {
      if (v < best.value - 1e-12) best = { alpha: RDA_GRID[j], gamma: RDA_GRID[i], value: v }
    }),
  )
  return best
}

/** The class predicted by RDA at (α, γ) at every point of a grid, `[row along y][column along x]`. */
export function rdaRegions(train: Labelled, alpha: number, gamma: number, axis: readonly number[]): number[][] {
  const rows = axis.flatMap((v) => axis.map((u) => [u, v]))
  const p = toFlat(rda(alpha, gamma).fit(train).predict(rows))
  return axis.map((_, i) => axis.map((__, j) => p[i * axis.length + j]))
}
