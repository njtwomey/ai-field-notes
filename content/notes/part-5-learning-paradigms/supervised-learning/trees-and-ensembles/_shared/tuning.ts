/**
 * The tuning study of the boosting figures: omai's gradient boosting on Friedman's first problem for two learning rates
 * and two tree depths, read back round by round on a validation set, with the round a patience rule stops at.
 */
import { gradientBoostingRegressor } from 'omai-engine/ensembles'
import { keyFromPath } from 'omai-engine/random'
import { friedmanRows } from './histogram'
import { stagedRaw } from './staged'

export type TuningInput = {
  rounds: number
  rates: [number, number]
  depths: [number, number]
  patience: number
  seed: number
}

/** One configuration's run: validation and test MSE after each round (round 0 is the mean), and where to stop. */
export type TuningCurve = {
  rate: number
  depth: number
  valid: number[]
  test: number[]
  /** The round with the lowest validation error. */
  best: number
  /** The round a patience rule stops at: the best round so far, once `patience` rounds have not improved on it. */
  stop: number
}

/**
 * Validation error against rounds for each pairing of the two rates and two depths: 500 training rows, 500 validation
 * rows that choose the stopping round, 2000 test rows that check it.
 */
export function tuningCurves(input: TuningInput, progress: (f: number) => void = () => {}): TuningCurve[] {
  const train = friedmanRows(500, input.seed, 11)
  const valid = friedmanRows(500, input.seed, 12)
  const test = friedmanRows(2000, input.seed, 13)
  const mse = (pred: ArrayLike<number>, y: readonly number[]) => {
    let s = 0
    for (let i = 0; i < y.length; i++) s += (pred[i] - y[i]) ** 2
    return s / y.length
  }
  const configs = input.rates.flatMap((rate) => input.depths.map((depth) => ({ rate, depth })))
  return configs.map(({ rate, depth }, k) => {
    const model = gradientBoostingRegressor({ nEstimators: input.rounds, learningRate: rate, maxDepth: depth }).fit(
      train,
      { key: keyFromPath(input.seed, 14, k) },
    )
    const curve = (rows: { x: number[][]; y: number[] }) => stagedRaw(model.params, rows.x).map((f) => mse(f, rows.y))
    const v = curve(valid)
    const best = v.indexOf(Math.min(...v))
    let stop = v.length - 1
    let bestSoFar = 0
    for (let m = 1; m < v.length; m++) {
      if (v[m] < v[bestSoFar]) bestSoFar = m
      else if (m - bestSoFar >= input.patience) {
        stop = bestSoFar
        break
      }
      if (m === v.length - 1) stop = bestSoFar
    }
    progress((k + 1) / configs.length)
    return { rate, depth, valid: v, test: curve(test), best, stop }
  })
}
