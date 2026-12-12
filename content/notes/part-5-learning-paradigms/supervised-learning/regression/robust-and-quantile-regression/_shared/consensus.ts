/**
 * RANSAC and Theil–Sen lines for the random-sample-consensus-and-theil-sen-regression figures. The data come from omai's
 * `linearOutliers` generator, RANSAC is omai's `ransacAlgorithm` (recorded trial by trial for a Player), the classical
 * Theil–Sen line is omai's `theilslopes` and the spatial-median Theil–Sen fit is omai's `theilSen`.
 */

import { generate } from 'omai-engine/data'
import { linearOutliers } from 'omai-engine/datasets'
import { theilSen } from 'omai-engine/linear'
import { keyFromPath } from 'omai-engine/random'
import { ransacAlgorithm, theilslopes } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { type Line, type LineData, lineAt, lineFit } from './robust'

/** Where the outliers of {@link outlierLine} sit: shifted up in y, at high leverage below the line, or half of each. */
export type OutlierKind = 'vertical' | 'leverage' | 'both'

/** The clean line of omai's `linearOutliers` generator at its defaults: y = 2 + 1.5 x with noise of standard deviation 1. */
export const CLEAN_LINE: Line = { intercept: 2, slope: 1.5 }

/**
 * A contaminated line from omai's `linearOutliers`: inliers on y = 2 + 1.5 x with x uniform on [0, 10] and Gaussian noise
 * of standard deviation 1; a fraction `contamination` of the rows are outliers of the given kind, 15 units from the
 * line. `outlier` marks them.
 */
export function outlierLine(
  seed: number,
  options: { readonly n: number; readonly contamination: number; readonly kind: OutlierKind },
): LineData {
  const { data, truth } = generate(linearOutliers, {
    knobs: { n: options.n, contamination: options.contamination, outliers: options.kind },
    key: keyFromPath(seed, 21),
  })
  const x = toFlat(data.x)
  const flags = truth.latents?.outlier
  const marked = Array.isArray(flags) ? flags.map(Boolean) : toFlat(flags as never).map((v) => v !== 0)
  return { x, y: toFlat(data.y), outlier: x.map((_, i) => marked[i] ?? false) }
}

/**
 * The classical Theil–Sen line (Theil 1950, Sen 1968; omai's `theilslopes`): the slope is the median of the pairwise
 * slopes and the intercept the median of y_i - slope x_i. Returns the sorted pairwise slopes too.
 */
export function sensSlopeLine(x: readonly number[], y: readonly number[]): { line: Line; slopes: number[] } {
  const f = theilslopes([...x], [...y], { method: 'joint' })
  return { line: { intercept: f.intercept, slope: f.slope }, slopes: toFlat(f.slopes) }
}

/** omai's `theilSen` (scikit-learn's `TheilSenRegressor`): the spatial median of the exact fits through every pair. */
export function spatialTheilSenLine(x: readonly number[], y: readonly number[]): Line {
  const f = theilSen().fit({ x: x.map((v) => [v]), y: [...y] })
  return { intercept: f.params.intercept, slope: f.params.coef[0] ?? 0 }
}

/** One RANSAC trial: its minimal sample, the line through it, the points it explains, and the best trial so far. */
export interface RansacTrial {
  readonly pair: number[]
  readonly line: Line
  readonly inliers: number[]
  readonly bestLine: Line
  readonly bestInliers: number[]
  /** Trials needed for the stop probability, given the best inlier fraction so far. */
  readonly required: number
}

/** A recorded RANSAC run: every trial, and the least-squares refit on the best trial's inliers. */
export interface RansacRun {
  readonly trials: RansacTrial[]
  readonly refit: Line
  readonly inliers: number[]
}

/**
 * RANSAC for a line, recorded trial by trial: omai's `ransacAlgorithm` with minimal samples of two points, each fitted
 * exactly by least squares, stepped by `iterate` until `maxTrials` or until the trial count for `stopProbability` is
 * reached. Each state holds its trial's sample, line and inliers (|residual| ≤ `threshold`). The final line is least
 * squares on the best trial's inliers, as omai's `ransac` returns.
 */
export function ransacTrace(
  x: readonly number[],
  y: readonly number[],
  options: {
    readonly threshold: number
    readonly maxTrials: number
    readonly stopProbability: number
    readonly seed: number
  },
): RansacRun {
  const { threshold, maxTrials, stopProbability, seed } = options
  const lineThrough = (idx: readonly number[]): Line =>
    lineFit(
      idx.map((i) => x[i] ?? 0),
      idx.map((i) => y[i] ?? 0),
    )
  const model = { fit: lineThrough, residual: (l: Line, i: number): number => (y[i] ?? 0) - lineAt(l, x[i] ?? 0) }
  const algorithm = ransacAlgorithm(
    x.map((_, i) => i),
    model,
    { minSamples: 2, residualThreshold: threshold, maxTrials, stopProbability },
  )
  const none: Line = { intercept: 0, slope: 0 }
  const trials: RansacTrial[] = []
  let best: readonly number[] = []
  let bestModel: Line | undefined
  for (const { t, state } of iterate(algorithm, { seed, maxSteps: maxTrials })) {
    best = state.bestInliers
    bestModel = state.bestModel
    if (t === 0) continue
    trials.push({
      pair: [...state.lastSample],
      line: state.lastModel ?? none,
      inliers: [...state.lastInliers],
      bestLine: state.bestModel ?? state.lastModel ?? none,
      bestInliers: [...state.bestInliers],
      required: state.required,
    })
  }
  const inliers = [...best]
  const refit = inliers.length >= 2 ? lineThrough(inliers) : (bestModel ?? none)
  return { trials, refit, inliers }
}

/** Trials needed so that, with inlier fraction w and samples of m points, some sample is all inliers with probability p. */
export function trialsNeeded(w: number, m: number, p: number): number {
  const clean = w ** m
  if (clean >= 1) return 1
  if (clean <= 0) return Number.POSITIVE_INFINITY
  return Math.ceil(Math.log(1 - p) / Math.log(1 - clean))
}
