/**
 * Separate least-squares fits against reduced-rank regression for outputs driven by a few shared signals, in the stage
 * worker. Data come from `lowRankOutputs` (`Y = X B + E` with `B` of a chosen rank). At each training size on a grid
 * the stage fits omai's `reducedRankRegression` at every rank, `multiOutputRegressor` of a least-squares
 * `linearModel` (one independent fit per output) and `regressorChain` of the same base, and measures the mean squared
 * error on 2000 held-out rows.
 */
import { reducedRankRegression } from 'omai-engine/decomposition'
import { multiOutputRegressor, regressorChain } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { toArray } from 'omai-engine/tensor'
import { lowRankOutputs } from '../_shared/multilabel-data'

export interface RankInput {
  readonly trueRank: number
  readonly noise: number
  readonly seed: number
}

export interface RankResult {
  readonly input: RankInput
  readonly sizes: number[]
  /** Held-out MSE of reduced-rank regression, `[size][rank - 1]`; the last rank is ordinary least squares. */
  readonly reduced: number[][]
  /** Held-out MSE of one least-squares fit per output, `[size]`. */
  readonly separate: number[]
  /** Held-out MSE of the regressor chain, `[size]`. */
  readonly chain: number[]
  /** The largest absolute gap between the chain's and the separate fits' held-out predictions, over all sizes. */
  readonly chainGap: number
}

export const FEATURES = 10
export const OUTPUTS = 6
export const SIZES = [15, 20, 30, 50, 80, 120, 200, 400, 800]
const N_TEST = 2000

const mse = (y: number[][], p: number[][]) => {
  let s = 0
  for (let i = 0; i < y.length; i++) for (let j = 0; j < y[i].length; j++) s += (y[i][j] - p[i][j]) ** 2
  return s / (y.length * (y[0]?.length ?? 1))
}

/** Fit every method at every training size. */
export function rankStudy(input: RankInput, progress: (fraction: number) => void): RankResult {
  const { trueRank, noise, seed } = input
  const options = { p: FEATURES, q: OUTPUTS, rank: trueRank, noise }
  const test = lowRankOutputs(seed, 2, N_TEST, options)
  const reduced: number[][] = []
  const separate: number[] = []
  const chain: number[] = []
  let chainGap = 0
  SIZES.forEach((n, s) => {
    const train = lowRankOutputs(seed, 1, n, options)
    reduced.push(
      Array.from({ length: OUTPUTS }, (_, r) =>
        mse(
          test.y,
          toArray(
            reducedRankRegression({ rank: r + 1 })
              .fit(train)
              .predict(test.x),
          ) as number[][],
        ),
      ),
    )
    const sep = toArray(
      multiOutputRegressor(linearModel({ family: 'gaussian', alpha: 0 }))
        .fit(train)
        .predict(test.x),
    ) as number[][]
    const ch = toArray(
      regressorChain(linearModel({ family: 'gaussian', alpha: 0 }))
        .fit(train)
        .predict(test.x),
    ) as number[][]
    separate.push(mse(test.y, sep))
    chain.push(mse(test.y, ch))
    for (let i = 0; i < sep.length; i++)
      for (let j = 0; j < OUTPUTS; j++) chainGap = Math.max(chainGap, Math.abs(sep[i][j] - ch[i][j]))
    progress((s + 1) / SIZES.length)
  })
  return { input, sizes: SIZES, reduced, separate, chain, chainGap }
}
