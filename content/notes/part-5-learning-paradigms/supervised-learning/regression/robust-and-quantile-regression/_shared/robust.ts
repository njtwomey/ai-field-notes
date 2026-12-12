/**
 * Lines fitted by robust and quantile losses, and the simulators the robust-and-quantile-regression figures draw from.
 * General methods come from omai-engine (least squares, Huber regression, quantile regression by linear programming,
 * the median absolute deviation, Tukey's biweight M-estimation, the `lineData` generator and the log-normal
 * distribution); least trimmed squares is omai's `leastTrimmedSquares`, called by the figure.
 */

import { generate } from 'omai-engine/data'
import { lineData } from 'omai-engine/datasets'
import { logNormal, normal, studentT } from 'omai-engine/dists'
import { huber, quantileRegression, robustLinearModel } from 'omai-engine/linear'
import { lstsq } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { medianAbsoluteDeviation } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

/** A fitted line `intercept + slope x`. */
export interface Line {
  readonly intercept: number
  readonly slope: number
}

/** The value of a line at x. */
export const lineAt = (l: Line, x: number): number => l.intercept + l.slope * x

/** The residuals `y - line(x)`. */
export const residualsOf = (l: Line, x: readonly number[], y: readonly number[]): number[] =>
  x.map((v, i) => (y[i] ?? 0) - lineAt(l, v))

/**
 * The least-squares line through (x, y): omai's `lstsq` on the design [1, x]. With weights, the weighted least-squares
 * line, from `lstsq` on the rows scaled by the square roots of the weights.
 */
export function lineFit(x: readonly number[], y: readonly number[], weights?: readonly number[]): Line {
  const r = x.map((_, i) => Math.sqrt(weights === undefined ? 1 : Math.max(0, weights[i] ?? 0)))
  const [intercept, slope] = toFlat(
    lstsq(
      x.map((v, i) => [r[i] ?? 1, (r[i] ?? 1) * v]),
      y.map((v, i) => (r[i] ?? 1) * v),
    ),
  )
  return { intercept: intercept ?? 0, slope: slope ?? 0 }
}

/** The tau-quantile regression line, exact by linear programming (omai's `quantileRegression`). */
export function quantileLine(x: readonly number[], y: readonly number[], tau: number): Line {
  const f = quantileRegression({ x: x.map((v) => [v]), y: [...y] }, { quantile: tau })
  return { intercept: f.intercept, slope: f.coef[0] ?? 0 }
}

/** The least-absolute-deviation (median regression) line. */
export const ladLine = (x: readonly number[], y: readonly number[]): Line => quantileLine(x, y, 0.5)

/** A robust fit: the line, the residual scale it used and the final weight of every point in [0, 1]. */
export interface RobustFit {
  readonly line: Line
  readonly scale: number
  readonly weights: number[]
}

/**
 * Huber regression with the scale estimated jointly (omai's `huber`, Huber's proposal 2 as scikit-learn's
 * `HuberRegressor`). `threshold` is the cut-off in units of the fitted scale, so the loss turns linear at
 * `threshold * scale`. The weights are the IRLS weights at the solution, `min(1, threshold * scale / |r|)`.
 */
export function huberLine(x: readonly number[], y: readonly number[], threshold: number): RobustFit {
  const f = huber({ epsilon: threshold, alpha: 0 }).fit({ x: x.map((v) => [v]), y: [...y] })
  const line = { intercept: f.params.intercept, slope: f.params.coef[0] ?? 0 }
  const scale = f.params.scale
  const delta = threshold * scale
  const weights = residualsOf(line, x, y).map((r) => (Math.abs(r) <= delta ? 1 : delta / Math.abs(r)))
  return { line, scale, weights }
}

/**
 * Tukey's biweight regression by iteratively reweighted least squares (omai's `robustLinearModel` with the Tukey norm),
 * started from `start` with the scale fixed at the normalised median absolute deviation of the starting residuals.
 * Weights are `(1 - (r / (c s))^2)^2` inside `c s` and 0 beyond.
 */
export function biweightLine(
  x: readonly number[],
  y: readonly number[],
  threshold: number,
  start: Line,
  maxIterations = 100,
): RobustFit {
  const scale = Math.max(medianAbsoluteDeviation(residualsOf(start, x, y), { scale: 'normal' }), 1e-9)
  const f = robustLinearModel({
    norm: 'tukey',
    c: threshold,
    scale: 'fixed',
    scaleValue: scale,
    start: { coef: [start.slope], intercept: start.intercept },
    maxIter: maxIterations,
    tol: 1e-12,
  }).fit({ x: x.map((v) => [v]), y: [...y] })
  return { line: { intercept: f.params.intercept, slope: f.params.coef[0] ?? 0 }, scale, weights: f.params.weights }
}

/**
 * Reweighted least trimmed squares: least squares on the points whose residual under the LTS line is within
 * `cutoff` robust standard deviations (the normalised median absolute deviation of the LTS residuals), the
 * efficiency step that robust software runs after LTS.
 */
export function reweightedLine(lts: Line, x: readonly number[], y: readonly number[], cutoff = 2.5): Line {
  const r = residualsOf(lts, x, y)
  const s = Math.max(medianAbsoluteDeviation(r, { scale: 'normal', center: 0 }), 1e-9)
  return lineFit(
    x,
    y,
    r.map((v) => (Math.abs(v) <= cutoff * s ? 1 : 0)),
  )
}

/** Points on a line: inputs, targets and which rows were contaminated. */
export interface LineData {
  readonly x: number[]
  readonly y: number[]
  readonly outlier: boolean[]
}

/** A line, its range of x and its Gaussian noise. */
export interface LineOptions {
  readonly n: number
  readonly intercept: number
  readonly slope: number
  readonly noise: number
  readonly range: readonly [number, number]
}

/**
 * `n` points on `intercept + slope x` with x uniform on `range` and Gaussian noise of standard deviation `noise`:
 * omai's `lineData` generator (a line on [-1, 1]) with x mapped affinely onto the range and the line's coefficients
 * changed to match.
 */
export function lineSample(seed: number, stream: number, options: LineOptions): { x: number[]; y: number[] } {
  const { n, intercept, slope, noise, range } = options
  const half = (range[1] - range[0]) / 2
  const centre = (range[0] + range[1]) / 2
  const d = generate(lineData, {
    knobs: { n, noise, intercept: intercept + slope * centre, slope: slope * half },
    key: keyFromPath(seed, stream),
  })
  return { x: toFlat(d.data.x).map((v) => centre + half * v), y: toFlat(d.data.y) }
}

/**
 * A line sample ({@link lineSample}) in which a fraction of the rows, chosen at random, have `shift` added to the target:
 * contamination in y only, all in one direction, so it biases least squares as well as adding variance.
 */
export function contaminatedLine(seed: number, options: LineOptions & { fraction: number; shift: number }): LineData {
  const { x, y } = lineSample(seed, 11, options)
  const order = Array.from(new Generator(keyFromPath(seed, 12)).permutation(options.n).data)
  const bad = new Set(order.slice(0, Math.round(options.fraction * options.n)))
  return { x, y: y.map((v, i) => v + (bad.has(i) ? options.shift : 0)), outlier: x.map((_, i) => bad.has(i)) }
}

/**
 * Good points from {@link lineSample}, of which the first fraction is replaced by a tight cluster of bad leverage
 * points around `centre` (Gaussian, standard deviation `spread` in each coordinate).
 */
export function leverageCluster(
  seed: number,
  options: LineOptions & { fraction: number; centre: readonly [number, number]; spread: number },
): LineData {
  const { n, fraction, centre, spread } = options
  const good = lineSample(seed, 13, options)
  const rng = new Generator(keyFromPath(seed, 14))
  const cx = Array.from(rng.normal([n]).data)
  const cy = Array.from(rng.normal([n]).data)
  const m = Math.round(fraction * n)
  return {
    x: good.x.map((v, i) => (i < m ? centre[0] + spread * (cx[i] ?? 0) : v)),
    y: good.y.map((v, i) => (i < m ? centre[1] + spread * (cy[i] ?? 0) : v)),
    outlier: good.x.map((_, i) => i < m),
  }
}

/**
 * A line with skewed noise: `y = intercept + slope x + e` with `e = u - E[u]` for u log-normal with log-scale
 * `sigma` (omai's `logNormal(0, sigma)`), so the noise has mean 0 and the conditional mean is the line, while the
 * conditional median is the line shifted by `median(u) - E[u] = 1 - exp(sigma^2 / 2)`.
 */
export function skewedLine(
  seed: number,
  options: {
    readonly n: number
    readonly intercept: number
    readonly slope: number
    readonly sigma: number
    readonly range: readonly [number, number]
  },
): { x: number[]; y: number[]; medianShift: number } {
  const { n, sigma } = options
  const { x, y } = lineSample(seed, 15, { ...options, noise: 0 })
  const u = logNormal(0, sigma)
  const mean = toFlat(u.mean())[0] ?? 1
  const median = toFlat(u.ppf([0.5]))[0] ?? 1
  const e = toFlat(u.sample(keyFromPath(seed, 16), [n]))
  return { x, y: y.map((v, i) => v + (e[i] ?? mean) - mean), medianShift: median - mean }
}

/** The noise of {@link funnel}: standard normal, or Student t with 3 degrees of freedom scaled to unit variance. */
export type FunnelNoise = 'gaussian' | 'student-t'

/** The standardised noise distribution of {@link funnel}. */
export const funnelNoise = (noise: FunnelNoise) =>
  noise === 'gaussian' ? normal(0, 1) : studentT(3, 0, 1 / Math.sqrt(3))

/**
 * Funnel data: x uniform on [0, 1] and `y = intercept + slope x + sd(x) e` with e standardised noise (Gaussian by
 * default), so every conditional quantile is the mean line plus `sd(x)` times a quantile of the noise.
 */
export function funnel(
  seed: number,
  stream: number,
  options: {
    readonly n: number
    readonly intercept: number
    readonly slope: number
    readonly sd: (x: number) => number
    readonly noise?: FunnelNoise
  },
): { x: number[]; y: number[] } {
  const { n, intercept, slope, sd } = options
  const rng = new Generator(keyFromPath(seed, 4, stream))
  const x = Array.from(rng.uniform([n], 0, 1).data)
  const e = toFlat(funnelNoise(options.noise ?? 'gaussian').sample(keyFromPath(seed, 5, stream), [n]))
  return { x, y: x.map((v, i) => intercept + slope * v + sd(v) * (e[i] ?? 0)) }
}
