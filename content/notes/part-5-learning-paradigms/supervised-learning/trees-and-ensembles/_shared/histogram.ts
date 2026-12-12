/**
 * Histogram split search for the figures of this category: one feature binned by omai's `binFeatures` (scikit-learn's
 * bin mapper), its per-bin sums of gradients and Hessians (`gradientHistogram`) and the second-order gain at each bin
 * edge (`histogramSplits`), beside the exact scan over every midpoint (`newtonSplitScan`). The boosting runs themselves
 * are omai's `histGradientBoostingRegressor`.
 */
import { generate } from 'omai-engine/data'
import { friedman1 } from 'omai-engine/datasets'
import {
  binFeatures,
  gradientHistogram,
  histGradientBoostingRegressor,
  histogramSplits,
  newtonSplitScan,
} from 'omai-engine/ensembles'
import { matrixView } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** Friedman's first problem (10 uniform features, 5 relevant, noise sd 1) as plain rows. */
export function friedmanRows(n: number, seed: number, part: number): { x: number[][]; y: number[] } {
  const data = generate(friedman1, { knobs: { n, noise: 1 }, key: keyFromPath(seed, part) }).data
  const d = data.x.shape[1] ?? 10
  const flat = toFlat(data.x)
  return { x: Array.from({ length: n }, (_, i) => flat.slice(i * d, (i + 1) * d)), y: toFlat(data.y) }
}

/** A split scan of one feature as plain arrays: each threshold and the gain of splitting there. */
export type SplitScan = { thresholds: number[]; gains: number[] }

/**
 * The second-order gain at every bin edge of one feature: the feature binned by omai's `binFeatures`, its gradient and
 * Hessian histograms (`gradientHistogram`) scanned bin by bin (`histogramSplits`) instead of row by row.
 */
export function histogramScan(
  x: readonly number[],
  g: readonly number[],
  h: readonly number[],
  maxBins: number,
  lambda: number,
): SplitScan {
  const binning = binFeatures(
    matrixView(
      x.map((v) => [v]),
      'histogramScan',
    ),
    maxBins,
  )
  const split = histogramSplits(gradientHistogram(binning, [...g], [...h]), { lambda })[0]
  return {
    thresholds: [...(binning.edges[0] ?? [])],
    gains: split === undefined ? (binning.edges[0] ?? []).map(() => Number.NaN) : toFlat(split.gains),
  }
}

/** The exact scan of one feature (every midpoint between distinct values), from omai's `newtonSplitScan`. */
export function exactSplitScan(
  x: readonly number[],
  g: readonly number[],
  h: readonly number[],
  lambda: number,
): SplitScan {
  const scan = newtonSplitScan([...x], [...g], [...h], { lambda })
  return { thresholds: toFlat(scan.thresholds), gains: toFlat(scan.gain) }
}

/** Gradients and Hessians of the squared loss at the starting prediction, the mean of y: g = mean - y, h = 1. */
export function squaredLossAtMean(y: readonly number[]): { g: number[]; h: number[] } {
  const mean = y.reduce((a, v) => a + v, 0) / y.length
  return { g: y.map((v) => mean - v), h: y.map(() => 1) }
}

export const BIN_LADDER = [2, 4, 8, 16, 32, 64, 128, 255]

export type BinsInput = { iterations: number; seed: number }
export type BinsResult = { bins: number[]; validMse: number[]; usedBins: number[] }

/**
 * Validation error against the number of bins: omai's histogram gradient boosting (squared loss, 31 leaves, at least 20
 * rows per leaf, learning rate 0.1) on 600 training rows of Friedman's problem, scored on 2000 fresh rows.
 */
export function validationAgainstBins(input: BinsInput, progress: (f: number) => void = () => {}): BinsResult {
  const train = friedmanRows(600, input.seed, 1)
  const valid = friedmanRows(2000, input.seed, 2)
  const validMse: number[] = []
  const usedBins: number[] = []
  BIN_LADDER.forEach((b, k) => {
    const model = histGradientBoostingRegressor({ nEstimators: input.iterations, maxBins: b }).fit(train, {
      key: keyFromPath(input.seed, 3, k),
    })
    const pred = toFlat(model.predict(valid.x))
    validMse.push(pred.reduce((a, p, i) => a + (p - valid.y[i]) ** 2, 0) / pred.length)
    usedBins.push(b)
    progress((k + 1) / BIN_LADDER.length)
  })
  return { bins: BIN_LADDER, validMse, usedBins }
}
