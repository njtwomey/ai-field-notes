/**
 * A two-term GAM fitted with the engine and read the way term plots read it: each smooth with its pointwise credible
 * band and partial residuals, the difference of a smooth between two values with its interval, concurvity, and the
 * partial dependence of the fitted model, which for an additive model equals the intercept plus the smooth.
 */
import { families } from 'omai-engine/dists'
import { partialDependence } from 'omai-engine/explain'
import {
  GAM_DEFAULTS,
  bandFromDesign,
  concurvity,
  evaluateDesign,
  fitContext,
  fitGam,
  gamProblem,
  gamResiduals,
  s,
  termBand,
  type GamFitContext,
  type GamHyper,
} from 'omai-engine/gam'
import type { Fitted } from 'omai-engine/learn'
import { ndtr } from 'omai-engine/numerics/special'
import { Generator, keyFromPath, poissonEach } from 'omai-engine/random'
import { item, tensor, toFlat, type TensorLike } from 'omai-engine/tensor'

export type Family = 'gaussian' | 'poisson'

/** The true effects on the link scale: a wave in x₁ and a bowl in x₂. */
export const EFFECTS: readonly [(x: number) => number, (x: number) => number] = [
  (x) => 0.8 * Math.sin(2 * Math.PI * x),
  (x) => 1.2 * (2 * x - 1) ** 2,
]
const INTERCEPT = 0.8
const NOISE = 0.4

/**
 * n points with link-scale predictor 0.8 + f₁(x₁) + f₂(x₂): Gaussian with standard deviation 0.4 (identity link) or
 * Poisson counts (log link). The inputs are correlated standard normals mapped to [0, 1], with correlation rho.
 */
export function simulateTerms(seed: number, rho: number, n: number, family: Family) {
  const r = new Generator(keyFromPath(1, seed))
  const z = Array.from({ length: n }, () => [item(r.normal([])), item(r.normal([]))])
  const x = z.map(([a, b]) => [item(ndtr(a)), item(ndtr(rho * a + Math.sqrt(1 - rho * rho) * b))])
  const eta = x.map(([a, b]) => INTERCEPT + EFFECTS[0](a) + EFFECTS[1](b))
  const y =
    family === 'poisson'
      ? Array.from(toFlat(poissonEach(eta.map(Math.exp), (i) => keyFromPath(2, seed, i))), Number)
      : eta.map((e) => e + NOISE * item(r.normal([])))
  return { x, y }
}

export type TermBandCurve = { fit: number[]; lower: number[]; upper: number[] }

export type TermPlotFit = {
  readonly ctx: GamFitContext
  readonly alpha: number
  readonly edf: readonly number[]
  /** The pointwise 95% band of each term on the link scale, over the grid. */
  readonly bands: readonly TermBandCurve[]
  /** Partial residuals of each term at the data: f̂_j(x_ij) plus the working residual. */
  readonly partial: readonly number[][]
  /** The true effects over the grid, centred over the data as the fitted smooths are. */
  readonly truth: readonly number[][]
  readonly concurvity: readonly { worst: number; observed: number }[]
  /** Partial dependence of the linear predictor on x₁ over pdGrid, minus the intercept. */
  readonly pd: readonly number[]
  /** max |PD₁(x) − α̂ − f̂₁(x)| over pdGrid. */
  readonly pdGap: number
}

const rowsOf = (v: readonly number[]) => v.map((g) => [g, g])

/** Fit the GAM by REML with a cubic regression spline of dimension k per input, and read off what the term plots show. */
export function fitTermPlots(
  data: { x: number[][]; y: number[] },
  family: Family,
  k: number,
  grid: readonly number[],
  pdGrid: readonly number[],
): TermPlotFit {
  const hyper: GamHyper = {
    ...GAM_DEFAULTS,
    terms: [s(0, { k }), s(1, { k })],
    ...(family === 'poisson' ? { family: families.poisson() } : {}),
  }
  const problem = gamProblem(data.x, data.y, hyper)
  const { state } = fitGam(problem, hyper)
  const ctx = fitContext(problem, state)
  const rows = rowsOf(grid)
  const bands = [0, 1].map((j) => {
    const b = termBand(ctx, j, rows)
    return { fit: Array.from(b.fit), lower: Array.from(b.lower), upper: Array.from(b.upper) }
  })
  const working = gamResiduals(ctx, 'working')
  const partial = [0, 1].map((j) => {
    const f = termBand(ctx, j, data.x).fit
    return data.y.map((_, i) => f[i] + working[i])
  })
  const truth = [0, 1].map((j) => {
    const m = data.x.reduce((acc, r) => acc + EFFECTS[j](r[j]), 0) / data.x.length
    return grid.map((g) => EFFECTS[j](g) - m)
  })
  const alpha = state.beta[0]
  // The fitted linear predictor as a model, so that the engine's partial dependence averages it over the data.
  const predict = (x: TensorLike) => {
    const { X, n } = evaluateDesign(problem.design, x)
    const p = problem.design.p
    return tensor(Array.from({ length: n }, (_, i) => state.beta.reduce((acc, b, j) => acc + X[i * p + j] * b, 0)))
  }
  const linearModel = { estimator: 'gam', kind: 'regressor', params: {}, predict } as unknown as Fitted
  const pdAverage = partialDependence(linearModel, data.x, [0], { values: [[...pdGrid]] }).average[0]
  const f1 = termBand(ctx, 0, rowsOf(pdGrid)).fit
  const pd = pdAverage.map((v) => v - alpha)
  return {
    ctx,
    alpha,
    edf: state.edfTerms,
    bands,
    partial,
    truth,
    concurvity: concurvity(ctx).map((c) => ({ worst: c.worst, observed: c.observed })),
    pd,
    pdGap: Math.max(...pd.map((v, i) => Math.abs(v - f1[i]))),
  }
}

/** f̂_j(a), f̂_j(b) and the difference f̂_j(b) − f̂_j(a) on the link scale, the difference with its 95% interval. */
export function termDifference(fit: TermPlotFit, j: number, a: number, b: number) {
  const { design } = fit.ctx.problem
  const { X } = evaluateDesign(design, [
    [a, a],
    [b, b],
  ])
  const p = design.p
  // Rows: the basis at a, at b, and their difference, whose credible band is that of f̂_j(b) − f̂_j(a).
  const rows = new Float64Array(3 * p)
  for (let c = 0; c < p; c++) {
    rows[c] = X[c]
    rows[p + c] = X[p + c]
    rows[2 * p + c] = X[p + c] - X[c]
  }
  const term = design.terms[j]
  const columns = Array.from({ length: term.width }, (_, c) => term.offset + c)
  const band = bandFromDesign(fit.ctx, rows, 3, columns, {})
  return { fa: band.fit[0], fb: band.fit[1], estimate: band.fit[2], lower: band.lower[2], upper: band.upper[2] }
}
