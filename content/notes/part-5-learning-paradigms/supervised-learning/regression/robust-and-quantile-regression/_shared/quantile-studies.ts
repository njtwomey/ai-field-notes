/**
 * The heavy computations of the quantile-regression figures, run in the stage worker: a fan of linear quantile
 * regressions, the coverage study of conformalised quantile regression, and nonlinear quantile bands from a quantile
 * regression forest and from quantile gradient boosting. Every method is an omai-engine call.
 */

import { generate } from 'omai-engine/data'
import { heteroscedastic } from 'omai-engine/datasets'
import {
  type FittedForestLike,
  forestWeights,
  gradientBoostingRegressor,
  randomForestRegressor,
} from 'omai-engine/ensembles'
import { conformalizedQuantileRegressor, intervalCoverage, weightedQuantile } from 'omai-engine/learn'
import { quantileRegressor } from 'omai-engine/linear'
import { meanPinballLoss } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { tensor, toFlat } from 'omai-engine/tensor'
import { funnel, type FunnelNoise, type Line, lineAt, quantileLine } from './robust'

// ---------------------------------------------------------------------------------------------------------------------
// A fan of linear quantile regressions

/** The levels of the fan: 0.05 to 0.95 in steps of 0.05. */
export const FAN_LEVELS = Array.from({ length: 19 }, (_, k) => Math.round(5 * (k + 1)) / 100)

/** Funnel data for the fan: mean 1 + 2x, noise standard deviation base + growth x. */
export interface FanInput {
  readonly n: number
  readonly base: number
  readonly growth: number
  readonly seed: number
}

export interface FanResult {
  readonly x: number[]
  readonly y: number[]
  /** One fitted line per level of {@link FAN_LEVELS}. */
  readonly lines: Line[]
}

/** Fit the linear quantile regression at every level of {@link FAN_LEVELS} to one funnel sample. */
export function quantileFan(input: FanInput, progress: (fraction: number) => void = () => {}): FanResult {
  const d = funnel(input.seed, 0, { n: input.n, intercept: 1, slope: 2, sd: (v) => input.base + input.growth * v })
  const lines = FAN_LEVELS.map((tau, k) => {
    progress(k / FAN_LEVELS.length)
    return quantileLine(d.x, d.y, tau)
  })
  return { x: d.x, y: d.y, lines }
}

// ---------------------------------------------------------------------------------------------------------------------
// Coverage of raw and conformalised quantile bands

/** Calibration-set sizes of the coverage study. */
export const CALIBRATION_SIZES = [10, 20, 50, 100, 200, 500]

/** Funnel data (mean 1 + 2x, standard deviation 0.1 + growth x) and the study's sizes. */
export interface CqrInput {
  readonly nTrain: number
  readonly alpha: number
  readonly growth: number
  readonly noise: FunnelNoise
  readonly trials: number
  readonly seed: number
}

export interface CqrResult {
  /** The first trial: training data, calibration data (the first 100 rows) and both bands on a grid. */
  readonly example: {
    readonly x: number[]
    readonly y: number[]
    readonly calX: number[]
    readonly calY: number[]
    readonly grid: number[]
    readonly rawLower: number[]
    readonly rawUpper: number[]
    readonly lower: number[]
    readonly upper: number[]
    readonly correction: number
  }
  /** Test coverage of the raw band in each trial. */
  readonly raw: number[]
  /** Test coverage of the conformalised band in each trial, one array per calibration size. */
  readonly conformal: number[][]
  /** Mean test width of the raw band, and of the conformalised band per calibration size. */
  readonly rawWidth: number
  readonly conformalWidth: number[]
}

const TEST_SIZE = 1000
const EXAMPLE_CALIBRATION = 100

/**
 * Repeat `trials` times: fit linear quantile regressions at alpha / 2 and 1 - alpha / 2 to `nTrain` funnel points,
 * conformalise them on the first m of 500 calibration points for each m in {@link CALIBRATION_SIZES} (omai's
 * `conformalizedQuantileRegressor` with one symmetric correction), and measure the coverage of both bands on 1000
 * test points.
 */
export function cqrStudy(input: CqrInput, progress: (fraction: number) => void = () => {}): CqrResult {
  const { nTrain, alpha, growth, noise, trials, seed } = input
  const sd = (v: number) => 0.1 + growth * v
  const draw = (trial: number, stream: number, n: number) =>
    funnel(seed, 1000 * trial + stream, { n, intercept: 1, slope: 2, sd, noise })
  const raw: number[] = []
  const conformal: number[][] = CALIBRATION_SIZES.map(() => [])
  let rawWidth = 0
  const conformalWidth = CALIBRATION_SIZES.map(() => 0)
  let example: CqrResult['example'] | undefined
  const grid = Array.from({ length: 41 }, (_, i) => i / 40)
  for (let t = 0; t < trials; t++) {
    progress(t / trials)
    const train = draw(t, 0, nTrain)
    const cal = draw(t, 1, CALIBRATION_SIZES[CALIBRATION_SIZES.length - 1] ?? 500)
    const test = draw(t, 2, TEST_SIZE)
    const data = { x: train.x.map((v) => [v]), y: train.y }
    const lower = quantileRegressor({ quantile: alpha / 2 }).fit(data)
    const upper = quantileRegressor({ quantile: 1 - alpha / 2 }).fit(data)
    const testX = test.x.map((v) => [v])
    const lo = toFlat(lower.predict(testX))
    const hi = toFlat(upper.predict(testX))
    const rawCoverage = intervalCoverage({ prediction: tensor(lo), lower: tensor(lo), upper: tensor(hi) }, test.y)
    raw.push(rawCoverage.coverage)
    rawWidth += rawCoverage.width / trials
    CALIBRATION_SIZES.forEach((m, j) => {
      const c = conformalizedQuantileRegressor(
        { lower, upper },
        { x: cal.x.slice(0, m).map((v) => [v]), y: cal.y.slice(0, m) },
        { alpha, symmetric: true },
      )
      const cov = intervalCoverage(c.predictInterval(testX), test.y)
      conformal[j]?.push(cov.coverage)
      conformalWidth[j] = (conformalWidth[j] ?? 0) + cov.width / trials
      if (t === 0 && m === EXAMPLE_CALIBRATION) {
        const band = c.predictInterval(grid.map((v) => [v]))
        const line = (f: typeof lower) => toFlat(f.predict(grid.map((v) => [v])))
        example = {
          x: train.x,
          y: train.y,
          calX: cal.x.slice(0, m),
          calY: cal.y.slice(0, m),
          grid,
          rawLower: line(lower),
          rawUpper: line(upper),
          lower: toFlat(band.lower),
          upper: toFlat(band.upper),
          correction: c.quantile,
        }
      }
    })
  }
  progress(1)
  if (example === undefined) throw new Error('cqrStudy: needs at least one trial')
  return { example, raw, conformal, rawWidth, conformalWidth }
}

// ---------------------------------------------------------------------------------------------------------------------
// Nonlinear quantile bands from trees

/** Data from omai's `heteroscedastic` generator (sin 2 pi x, noise 0.1 + growth x) and the two models' settings. */
export interface TreeInput {
  readonly n: number
  readonly growth: number
  readonly trees: number
  readonly minLeaf: number
  readonly learningRate: number
  readonly depth: number
  readonly seed: number
}

/** Lower, middle and upper curves of a band on the grid. */
export interface BandCurves {
  readonly lower: number[]
  readonly median: number[]
  readonly upper: number[]
}

/** Test-set scores of one band. */
export interface BandScores {
  readonly coverage: number
  readonly width: number
  /** Mean pinball loss of the lower and upper curves on the test set. */
  readonly pinball: number
}

export interface TreeResult {
  readonly x: number[]
  readonly y: number[]
  readonly grid: number[]
  readonly truth: BandCurves
  readonly forest: BandCurves
  readonly boosting: BandCurves
  readonly forestScores: BandScores
  readonly boostingScores: BandScores
}

/** The levels of the tree bands: a 90% band and the median. */
export const TREE_LEVELS = [0.05, 0.5, 0.95] as const

/** The mean pinball loss of quantile predictions q at level tau (omai's `meanPinballLoss`). */
const pinball = (tau: number, y: readonly number[], q: readonly number[]): number =>
  meanPinballLoss([...y], [...q], { alpha: tau }).estimate.value

function scoresOf(y: readonly number[], lower: readonly number[], upper: readonly number[]): BandScores {
  const cov = intervalCoverage(
    { prediction: tensor([...lower]), lower: tensor([...lower]), upper: tensor([...upper]) },
    [...y],
  )
  return {
    coverage: cov.coverage,
    width: cov.width,
    pinball: (pinball(TREE_LEVELS[0], y, lower) + pinball(TREE_LEVELS[2], y, upper)) / 2,
  }
}

/**
 * Conditional quantiles of a quantile regression forest with Meinshausen's weights: every tree spreads weight evenly
 * over all the training rows in the query's leaf, in or out of its bootstrap sample. omai's `forestWeights` counts rows
 * by their bootstrap multiplicity; with the counts dropped it gives the paper's weights. Returns one array per level.
 */
function forestQuantiles(
  forest: FittedForestLike,
  xTrain: number[][],
  yTrain: readonly number[],
  xNew: number[][],
  levels: readonly number[],
): number[][] {
  const n = xTrain.length
  const w = forestWeights({ params: { ...forest.params, bags: [] } }, xTrain, xNew).data
  const rows = xNew.map((_, r) => w.subarray(r * n, (r + 1) * n))
  return levels.map((q) => rows.map((row) => weightedQuantile(yTrain, row, q)))
}

/**
 * Fit a quantile regression forest (omai's `randomForestRegressor` read through `forestWeights`) and three
 * quantile gradient-boosting models (omai's `gradientBoostingRegressor` with the quantile loss) to one sample, and
 * score their 90% bands on 2000 fresh test points.
 */
export function treeQuantiles(input: TreeInput, progress: (fraction: number) => void = () => {}): TreeResult {
  const knobs = { n: input.n, base: 0.1, slope: input.growth }
  const train = generate(heteroscedastic, { knobs, key: keyFromPath(input.seed, 6, 0) })
  const test = generate(heteroscedastic, { knobs: { ...knobs, n: 2000 }, key: keyFromPath(input.seed, 6, 1) })
  const x = toFlat(train.data.x)
  const y = toFlat(train.data.y)
  const xRows = x.map((v) => [v])
  const testRows = toFlat(test.data.x).map((v) => [v])
  const testY = toFlat(test.data.y)
  const grid = Array.from({ length: 101 }, (_, i) => i / 100)
  const gridRows = grid.map((v) => [v])
  const truthAt = (q: number) => toFlat(train.truth.quantile?.(tensor(gridRows), q) ?? tensor(grid.map(() => 0)))
  const truth = { lower: truthAt(0.05), median: truthAt(0.5), upper: truthAt(0.95) }
  progress(0.05)
  const forest = randomForestRegressor({ nEstimators: input.trees, minSamplesLeaf: input.minLeaf }).fit(
    { x: xRows, y },
    { key: keyFromPath(input.seed, 7) },
  )
  progress(0.3)
  const [fLo = [], fMid = [], fHi = []] = forestQuantiles(forest, xRows, y, [...gridRows, ...testRows], TREE_LEVELS)
  const at = grid.length
  progress(0.45)
  const boosted = TREE_LEVELS.map((q, k) => {
    progress(0.45 + 0.18 * k)
    return gradientBoostingRegressor({
      loss: 'quantile',
      alpha: q,
      nEstimators: input.trees,
      learningRate: input.learningRate,
      maxDepth: input.depth,
    }).fit({ x: xRows, y }, { key: keyFromPath(input.seed, 8, k) })
  })
  const predict = (k: number, rows: number[][]) => toFlat(boosted[k]?.predict(rows) ?? tensor(rows.map(() => 0)))
  const forestBand = { lower: fLo.slice(0, at), median: fMid.slice(0, at), upper: fHi.slice(0, at) }
  const boostingBand = { lower: predict(0, gridRows), median: predict(1, gridRows), upper: predict(2, gridRows) }
  progress(1)
  return {
    x,
    y,
    grid,
    truth,
    forest: forestBand,
    boosting: boostingBand,
    forestScores: scoresOf(testY, fLo.slice(at), fHi.slice(at)),
    boostingScores: scoresOf(testY, predict(0, testRows), predict(2, testRows)),
  }
}

/** The value of a line at each grid point (for drawing a fitted quantile line). */
export const lineOn = (l: Line, grid: readonly number[]): number[] => grid.map((v) => lineAt(l, v))
