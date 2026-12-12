/**
 * RANSAC and Theil–Sen lines for the random-sample-consensus-and-theil-sen-regression figures. The data come from omai's
 * `linearOutliers` generator, RANSAC is omai's `ransacAlgorithm` (recorded trial by trial for a Player), and the
 * spatial-median Theil–Sen fit is omai's `theilSen`. The classical Theil–Sen line (the median of the pairwise slopes,
 * Sen's slope) is composed here from omai's `median`, as a stand-in for a missing engine `theilslopes`
 * (see OMAI_ENGINE_GAPS.md).
 */

import { generate } from 'omai-engine/data'
import { linearOutliers } from 'omai-engine/datasets'
import { theilSen } from 'omai-engine/linear'
import { keyFromPath } from 'omai-engine/random'
import { median, ransacAlgorithm, type RansacState } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { type Algorithm, runAlgorithm } from 'omai-engine/trace'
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

/** The slopes (y_j - y_i) / (x_j - x_i) of every pair i < j with x_i ≠ x_j, sorted. */
export function pairwiseSlopes(x: readonly number[], y: readonly number[]): number[] {
  const slopes: number[] = []
  for (let i = 0; i < x.length; i++)
    for (let j = i + 1; j < x.length; j++) {
      const dx = (x[j] ?? 0) - (x[i] ?? 0)
      if (dx !== 0) slopes.push(((y[j] ?? 0) - (y[i] ?? 0)) / dx)
    }
  return slopes.sort((a, b) => a - b)
}

/**
 * The classical Theil–Sen line (Theil 1950, Sen 1968; scipy's `theilslopes`): the slope is the median of the pairwise
 * slopes and the intercept the median of y_i - slope x_i. Stands in for a missing engine `theilslopes`; omai's
 * `theilSen` is the multivariate form, the spatial median of the pairs' exact fits.
 */
export function sensSlopeLine(x: readonly number[], y: readonly number[]): { line: Line; slopes: number[] } {
  const slopes = pairwiseSlopes(x, y)
  const slope = slopes.length > 0 ? median(slopes) : 0
  const intercept = median(x.map((v, i) => (y[i] ?? 0) - slope * v))
  return { line: { intercept, slope }, slopes }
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
 * exactly by least squares, run by `runAlgorithm` until `maxTrials` or until the trial count for `stopProbability` is
 * reached. The sample of each trial is read from the fit calls (one per step) and its inliers are the points with
 * |residual| ≤ `threshold`, the engine's rule. The final line is least squares on the best trial's inliers, as omai's
 * `ransac` returns.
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
  const inliersOf = (l: Line): number[] =>
    x.map((v, i) => (Math.abs((y[i] ?? 0) - lineAt(l, v)) <= threshold ? i : -1)).filter((i) => i >= 0)
  let last: { pair: number[]; line: Line } = { pair: [], line: { intercept: 0, slope: 0 } }
  const model = {
    fit: (idx: readonly number[]): Line => {
      const line = lineThrough(idx)
      last = { pair: [...idx], line }
      return line
    },
    residual: (l: Line, i: number): number => (y[i] ?? 0) - lineAt(l, x[i] ?? 0),
  }
  const inner = ransacAlgorithm(
    x.map((_, i) => i),
    model,
    { minSamples: 2, residualThreshold: threshold, maxTrials, stopProbability },
  )
  const trials: RansacTrial[] = []
  const recorded: Algorithm<RansacState<Line>> = {
    ...inner,
    step: (state, ctx) => {
      const next = inner.step(state, ctx)
      const best = next.bestModel ?? last.line
      trials.push({
        pair: last.pair,
        line: last.line,
        inliers: inliersOf(last.line),
        bestLine: best,
        bestInliers: [...next.bestInliers],
        required: next.required,
      })
      return next
    },
  }
  const run = runAlgorithm(recorded, { maxSteps: maxTrials, seed })
  const inliers = [...run.state.bestInliers]
  const refit = inliers.length >= 2 ? lineThrough(inliers) : (run.state.bestModel ?? last.line)
  return { trials, refit, inliers }
}

/** Trials needed so that, with inlier fraction w and samples of m points, some sample is all inliers with probability p. */
export function trialsNeeded(w: number, m: number, p: number): number {
  const clean = w ** m
  if (clean >= 1) return 1
  if (clean <= 0) return Number.POSITIVE_INFINITY
  return Math.ceil(Math.log(1 - p) / Math.log(1 - clean))
}
