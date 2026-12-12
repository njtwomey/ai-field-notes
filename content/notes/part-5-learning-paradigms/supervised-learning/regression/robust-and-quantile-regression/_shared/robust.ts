/**
 * Lines fitted by robust and quantile losses, and the simulators the robust-and-quantile-regression figures draw from.
 * General methods come from omai-engine (least squares, Huber regression, quantile regression by linear programming,
 * the median absolute deviation, the `lineData` generator and the log-normal distribution). Two fits the engine does
 * not have yet are composed here from engine calls, each marked as a stand-in: Tukey's biweight regression and least
 * trimmed squares (see OMAI_ENGINE_GAPS.md).
 */

import { generate } from 'omai-engine/data'
import { lineData } from 'omai-engine/datasets'
import { logNormal, normal, studentT } from 'omai-engine/dists'
import { huber, quantileRegression } from 'omai-engine/linear'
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
 * Tukey's biweight regression by iteratively reweighted least squares, started from `start` with the scale fixed at
 * the normalised median absolute deviation of the starting residuals (statsmodels' RLM with `TukeyBiweight`).
 * Weights are `(1 - (r / (c s))^2)^2` inside `c s` and 0 beyond. Stands in for a missing engine
 * `robustLinearModel` (omai-engine has the biweight only for a location, `mEstimateLocation`).
 */
export function biweightLine(
  x: readonly number[],
  y: readonly number[],
  threshold: number,
  start: Line,
  maxIterations = 100,
): RobustFit {
  const scale = Math.max(medianAbsoluteDeviation(residualsOf(start, x, y), { scale: 'normal' }), 1e-9)
  const cut = threshold * scale
  const weightsOf = (l: Line): number[] =>
    residualsOf(l, x, y).map((r) => (Math.abs(r) < cut ? (1 - (r / cut) ** 2) ** 2 : 0))
  let line = start
  for (let it = 0; it < maxIterations; it++) {
    const w = weightsOf(line)
    if (w.filter((v) => v > 0).length < 2) break
    const next = lineFit(x, y, w)
    const change = Math.abs(next.intercept - line.intercept) + Math.abs(next.slope - line.slope)
    line = next
    if (change < 1e-10) break
  }
  return { line, scale, weights: weightsOf(line) }
}

/** A least-trimmed-squares fit: the line, the h points it keeps and the sum of their squared residuals. */
export interface TrimmedFit {
  readonly line: Line
  readonly subset: number[]
  readonly objective: number
}

/** The indices of the h smallest squared residuals of a line, in increasing order of index. */
function smallest(l: Line, x: readonly number[], y: readonly number[], h: number): number[] {
  const r2 = residualsOf(l, x, y).map((r) => r * r)
  return [...r2.keys()]
    .sort((a, b) => (r2[a] ?? 0) - (r2[b] ?? 0))
    .slice(0, h)
    .sort((a, b) => a - b)
}

/** The least-trimmed-squares objective: the sum of the h smallest squared residuals. */
export function trimmedObjective(l: Line, x: readonly number[], y: readonly number[], h: number): number {
  return residualsOf(l, x, y)
    .map((r) => r * r)
    .sort((a, b) => a - b)
    .slice(0, h)
    .reduce((s, v) => s + v, 0)
}

/**
 * One concentration step (C-step) of FAST-LTS: keep the h points with the smallest squared residuals under `line` and
 * refit least squares to them. The trimmed objective never increases (Rousseeuw and Van Driessen 2006).
 */
export function concentrationStep(l: Line, x: readonly number[], y: readonly number[], h: number): TrimmedFit {
  const subset = smallest(l, x, y, h)
  const keep = new Set(subset)
  const line = lineFit(
    x,
    y,
    x.map((_, i) => (keep.has(i) ? 1 : 0)),
  )
  return { line, subset, objective: trimmedObjective(line, x, y, h) }
}

/**
 * Least trimmed squares for a line by FAST-LTS: `starts` random pairs of points each give a line, concentration steps
 * refine it until its subset stops changing, and the fit with the smallest trimmed objective wins. `h` defaults to
 * `floor((n + p + 1) / 2)` with p = 2, the choice with the highest breakdown point. Stands in for a missing engine
 * `leastTrimmedSquares`.
 */
export function ltsLine(
  x: readonly number[],
  y: readonly number[],
  options: { readonly h?: number; readonly starts?: number; readonly seed?: number } = {},
): TrimmedFit {
  const n = x.length
  const h = options.h ?? Math.floor((n + 3) / 2)
  const rng = new Generator(keyFromPath(options.seed ?? 0, 0))
  const picks = Array.from(rng.integers(0, n, [2 * (options.starts ?? 200)]).data)
  let best: TrimmedFit | undefined
  for (let s = 0; s + 1 < picks.length; s += 2) {
    const i = picks[s] ?? 0
    const j = picks[s + 1] ?? 0
    const dx = (x[j] ?? 0) - (x[i] ?? 0)
    if (i === j || Math.abs(dx) < 1e-12) continue
    const slope = ((y[j] ?? 0) - (y[i] ?? 0)) / dx
    let fit: TrimmedFit = {
      line: { intercept: (y[i] ?? 0) - slope * (x[i] ?? 0), slope },
      subset: [],
      objective: Number.POSITIVE_INFINITY,
    }
    for (let step = 0; step < 20; step++) {
      const next = concentrationStep(fit.line, x, y, h)
      const same = next.subset.length === fit.subset.length && next.subset.every((v, k) => v === fit.subset[k])
      fit = next
      if (same) break
    }
    if (best === undefined || fit.objective < best.objective) best = fit
  }
  return best ?? concentrationStep(lineFit(x, y), x, y, h)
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
