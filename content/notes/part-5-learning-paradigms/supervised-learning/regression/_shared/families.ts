/**
 * One dataset fitted three ways for the regression overview: the same sample with the loss changed (least squares,
 * Huber, least absolute deviations), with the function class changed (a line, a cubic smoothing spline, local linear
 * kernel regression) and with the output changed (a Bayesian linear predictive band, a pair of quantile lines).
 * Every fit is an omai-engine call; this module only builds the sample and collects the curves and readouts.
 */
import { curve } from 'omai-engine/datasets'
import { designOf, huber, maximiseEvidence, posteriorPredictive, quantileRegression } from 'omai-engine/linear'
import { makeSmoothingSpline } from 'omai-engine/numerics/interpolate'
import { lstsq } from 'omai-engine/numerics/linalg'
import { keyFromPath } from 'omai-engine/random'
import { localLinear } from 'omai-engine/stats/smoothing'
import { add, mul, sin, toFlat } from 'omai-engine/tensor'

/** The range of x. */
export const X_RANGE: [number, number] = [0, 10]
/** Clean points in the sample. */
export const N_CLEAN = 60
/** The local-linear bandwidth (Gaussian kernel). */
export const BANDWIDTH = 0.8
/** The two quantile levels and the matching two-sided Gaussian multiplier of the 90% bands. */
export const TAUS: [number, number] = [0.05, 0.95]
export const Z90 = 1.6449
/** The evaluation grid. */
export const GRID = Array.from({ length: 201 }, (_, k) => (10 * k) / 200)

/** The regression function f(x) = 2 + 0.5 x + sin(x). */
export const trueMean = (x: number): number => 2 + 0.5 * x + Math.sin(x)
/** The noise standard deviation s(x) = 0.2 + 0.08 x, growing from 0.2 to 1. */
export const noiseSd = (x: number): number => 0.2 + 0.08 * x

/** A line `intercept + slope x`. */
export interface Line {
  readonly intercept: number
  readonly slope: number
}
export const lineAt = (l: Line, x: number): number => l.intercept + l.slope * x

/**
 * N_CLEAN points from omai's `curve` generator on [0, 10] with mean {@link trueMean} and unit Gaussian noise, the noise
 * then scaled by {@link noiseSd}(x) so that the spread grows with x.
 */
export function cleanSample(seed: number): { x: number[]; y: number[] } {
  const d = curve(keyFromPath(seed, 0), {
    fn: (x) => add(add(2, mul(0.5, x)), sin(x)),
    range: X_RANGE,
    n: N_CLEAN,
    noise: 1,
  }).data
  const x = toFlat(d.x)
  const y = toFlat(d.y)
  return { x, y: x.map((v, i) => trueMean(v) + noiseSd(v) * ((y[i] ?? 0) - trueMean(v))) }
}

const columns = (x: readonly number[]) => x.map((v) => [v])

/** The least-squares line (omai's `lstsq` on the design [1, x]). */
export function leastSquaresLine(x: readonly number[], y: readonly number[]): Line {
  const [intercept, slope] = toFlat(
    lstsq(
      x.map((v) => [1, v]),
      [...y],
    ),
  )
  return { intercept: intercept ?? 0, slope: slope ?? 0 }
}

/** The Huber line with its scale estimated jointly (omai's `huber`, threshold 1.35 scale units, no penalty). */
export function huberLine(x: readonly number[], y: readonly number[]): Line {
  const f = huber({ epsilon: 1.35, alpha: 0 }).fit({ x: columns(x), y: [...y] })
  return { intercept: f.params.intercept, slope: f.params.coef[0] ?? 0 }
}

/** The tau-quantile line by linear programming (omai's `quantileRegression`); tau = 0.5 is least absolute deviations. */
export function quantileLine(x: readonly number[], y: readonly number[], tau: number): Line {
  const f = quantileRegression({ x: columns(x), y: [...y] }, { quantile: tau })
  return { intercept: f.intercept, slope: f.coef[0] ?? 0 }
}

/** Sort by x and separate exact ties by 1e-6, since the smoothing spline needs strictly increasing x. */
function sortedStrict(x: readonly number[], y: readonly number[]): { x: number[]; y: number[] } {
  const order = x.map((_, i) => i).sort((a, b) => (x[a] ?? 0) - (x[b] ?? 0))
  const xs: number[] = []
  const ys: number[] = []
  for (const i of order) {
    const prev = xs[xs.length - 1]
    const v = x[i] ?? 0
    xs.push(prev !== undefined && v <= prev ? prev + 1e-6 : v)
    ys.push(y[i] ?? 0)
  }
  return { x: xs, y: ys }
}

/** The cubic smoothing spline with its penalty chosen by GCV (omai's `makeSmoothingSpline`) on {@link GRID}. */
export function smoothingSplineCurve(x: readonly number[], y: readonly number[]): { y: number[]; df: number } {
  const s = sortedStrict(x, y)
  const fit = makeSmoothingSpline(s.x, s.y)
  return { y: toFlat(fit.spline.evaluate(GRID)), df: fit.degreesOfFreedom }
}

/** Local linear kernel regression with a Gaussian kernel of bandwidth {@link BANDWIDTH} (omai's `localLinear`). */
export const localLinearCurve = (x: readonly number[], y: readonly number[]): number[] =>
  toFlat(localLinear([...x], [...y], GRID, { bandwidth: BANDWIDTH, kernel: 'gaussian' }))

/** The root mean squared distance of a curve on {@link GRID} from the true mean. */
export const rmseToTruth = (curveY: readonly number[]): number =>
  Math.sqrt(GRID.reduce((s, v, k) => s + ((curveY[k] ?? 0) - trueMean(v)) ** 2, 0) / GRID.length)

/** A predictive band on {@link GRID}: centre, lower and upper edges. */
export interface Band {
  readonly centre: number[]
  readonly lower: number[]
  readonly upper: number[]
}

/**
 * Bayesian linear regression on the basis [1, x] with the prior and noise precisions set by evidence maximisation
 * (omai's `maximiseEvidence`), and its 90% posterior predictive band (omai's `posteriorPredictive`).
 */
export function bayesianBand(x: readonly number[], y: readonly number[]): Band & { noiseSd: number } {
  const design = designOf({ x: x.map((v) => [1, v]), y: [...y] }, 'regression overview')
  const fit = maximiseEvidence(design, { alpha: 1, beta: 1 }, { maxIter: 500 })
  const p = posteriorPredictive(
    fit.posterior,
    GRID.map((v) => [1, v]),
    fit.beta,
  )
  const sd = p.variance.map(Math.sqrt)
  return {
    centre: p.mean,
    lower: p.mean.map((m, k) => m - Z90 * (sd[k] ?? 0)),
    upper: p.mean.map((m, k) => m + Z90 * (sd[k] ?? 0)),
    noiseSd: 1 / Math.sqrt(fit.beta),
  }
}

/** The 5% and 95% quantile lines and the LAD line between them. */
export function quantileBand(x: readonly number[], y: readonly number[]): Band & { lines: [Line, Line, Line] } {
  const lo = quantileLine(x, y, TAUS[0])
  const mid = quantileLine(x, y, 0.5)
  const hi = quantileLine(x, y, TAUS[1])
  return {
    centre: GRID.map((v) => lineAt(mid, v)),
    lower: GRID.map((v) => lineAt(lo, v)),
    upper: GRID.map((v) => lineAt(hi, v)),
    lines: [lo, mid, hi],
  }
}

/** The fraction of the points (x, y) that lie between the band's edges, interpolated linearly on {@link GRID}. */
export function coverage(band: Band, x: readonly number[], y: readonly number[]): number {
  const at = (edge: readonly number[], v: number) => {
    const k = Math.min(GRID.length - 2, Math.max(0, Math.floor((v / 10) * 200)))
    const t = (v - (GRID[k] ?? 0)) / ((GRID[k + 1] ?? 1) - (GRID[k] ?? 0))
    return (edge[k] ?? 0) * (1 - t) + (edge[k + 1] ?? 0) * t
  }
  const inside = x.filter((v, i) => (y[i] ?? 0) >= at(band.lower, v) && (y[i] ?? 0) <= at(band.upper, v)).length
  return inside / Math.max(1, x.length)
}

/** The width of a band at the grid point nearest to x. */
export function widthAt(band: Band, v: number): number {
  const k = Math.round((v / 10) * 200)
  return (band.upper[k] ?? 0) - (band.lower[k] ?? 0)
}
