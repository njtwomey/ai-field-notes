/**
 * The nested cross-validation study behind `NestedOptimismSpecimen`, composed from omai-engine: per replicate dataset,
 * ridge regression (`linearModel`, Gaussian family) tuned over the penalty by 5-fold `gridSearchCV` on all the data
 * (the unnested estimate) and by `nestedCrossValidation` with 5 outer and 5 inner folds.
 */
import { gridSearchCV, kFold, nestedCrossValidation } from 'omai-engine/learn/model-selection'
import { linearModel } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** The ridge penalties searched, on the summed squared error (l2); linearModel's alpha is l2 / n. */
export const PENALTIES = [0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000] as const

export interface NestedInput {
  readonly n: number
  readonly features: number
  readonly replicates: number
}

/** One replicate: the nested and unnested MSE, and the penalty λ each outer fold chose. */
export interface NestedRun {
  readonly nestedScore: number
  readonly unnestedScore: number
  readonly optimism: number
  readonly chosen: number[]
}

/** Three informative features among `features`, unit noise: y = x₁ − 0.8x₂ + 0.5x₃ + ε. */
function replicate(n: number, features: number, r: number) {
  const g = new Generator(keyFromPath(0, 'nested', 'replicate', r))
  const x = toArray(g.normal([n, features])) as number[][]
  const e = toFlat(g.normal([n]))
  return { x, y: x.map((row, i) => row[0] - 0.8 * row[1] + 0.5 * row[2] + e[i]) }
}

export function nestedStudy(input: NestedInput, progress: (fraction: number) => void = () => {}): NestedRun[] {
  const { n, features, replicates } = input
  const grid = { alpha: PENALTIES.map((p) => p / n) }
  const scoring = 'neg_mean_squared_error'
  return Array.from({ length: replicates }, (_, r) => {
    const data = replicate(n, features, r)
    const estimator = linearModel({ family: 'gaussian' })
    const unnested = -gridSearchCV(estimator, grid, data, { cv: kFold(5), scoring }).bestScore
    const nested = nestedCrossValidation(estimator, grid, data, { outerCv: kFold(5), innerCv: kFold(5), scoring })
    progress((r + 1) / replicates)
    return {
      nestedScore: -nested.mean,
      unnestedScore: unnested,
      optimism: -nested.mean - unnested,
      chosen: nested.chosen.map((c) => Number(c.alpha) * n),
    }
  })
}
