/**
 * LOESS as the local-regression note draws it, composed on omai: the curve from omai's `loess` (Cleveland's local
 * polynomial on the nearest span·n points with tricube weights, bisquare robustness for the symmetric family), and the
 * pieces the figure shows beside it: the robustness weights of the last pass, the local fit at one target point and
 * the effective degrees of freedom.
 */
import { inv, solve } from 'omai-engine/numerics/linalg'
import { median } from 'omai-engine/stats'
import { loess } from 'omai-engine/stats/smoothing'
import { toArray, toFlat } from 'omai-engine/tensor'

export type Degree = 0 | 1 | 2

/** One local fit: its value at x₀, its polynomial coefficients in (x − x₀), its half-width and y₀'s self-weight. */
export type LocalFit = { value: number; coef: number[]; h: number; selfWeight: number }

const tricube = (u: number) => (u < 1 ? (1 - u ** 3) ** 3 : 0)

/** The neighbourhood size of omai's `loess`: ⌊span·n⌋ points, at least degree + 1. */
const neighbours = (n: number, span: number, degree: Degree) => Math.min(n, Math.max(degree + 1, Math.floor(n * span)))

/**
 * The weighted polynomial fit at x₀ with tricube weights over the nearest points (the rule omai's `loess` uses), times
 * the robustness weights. The self-weight is [(XᵀWX)⁻¹]₀₀, the weight of yᵢ in its own fitted value per unit wᵢ.
 */
export function localFit(
  x0: number,
  x: number[],
  y: number[],
  robust: number[],
  span: number,
  degree: Degree,
): LocalFit {
  const dist = x.map((xi) => Math.abs(xi - x0))
  const h = [...dist].sort((a, b) => a - b)[neighbours(x.length, span, degree) - 1] || 1e-300
  const w = dist.map((d, i) => tricube(d / h) * robust[i])
  const p = degree + 1
  const rows = x.map((xi) => Array.from({ length: p }, (_, k) => (xi - x0) ** k))
  const xtwx = Array.from({ length: p }, (_, j) =>
    Array.from({ length: p }, (_, k) => rows.reduce((s, r, i) => s + w[i] * r[j] * r[k], 0)),
  )
  const xtwy = Array.from({ length: p }, (_, j) => rows.reduce((s, r, i) => s + w[i] * r[j] * y[i], 0))
  const coef = toFlat(solve(xtwx, xtwy))
  const selfWeight = (toArray(inv(xtwx)) as number[][])[0][0]
  return { value: coef[0], coef, h, selfWeight }
}

/**
 * The bisquare robustness weights after `iterations` passes, as omai's symmetric `loess` computes them: from the
 * residuals of the fit with one pass fewer, scaled by six median absolute residuals. All ones for no passes.
 */
export function robustWeights(x: number[], y: number[], span: number, degree: Degree, iterations: number): number[] {
  if (iterations === 0) return x.map(() => 1)
  const fitted = toFlat(loess(x, y, { span, degree, family: 'symmetric', iterations: iterations - 1 }))
  const res = y.map((yi, i) => Math.abs(yi - fitted[i]))
  const s = median(res)
  return res.map((r) => {
    const u = s === 0 ? (r > 0 ? 1 : 0) : r / (6 * s)
    return u < 1 ? (1 - u * u) ** 2 : 0
  })
}

/**
 * LOESS on a grid, the robustness weights of the last pass and the effective degrees of freedom Σᵢ lᵢ(xᵢ) (the trace
 * of the smoother matrix, with lᵢ(xᵢ) = robustᵢ · [(XᵀWX)⁻¹]₀₀ at x₀ = xᵢ).
 */
export function loessFit(x: number[], y: number[], grid: number[], span: number, degree: Degree, iterations: number) {
  const robust = robustWeights(x, y, span, degree, iterations)
  const curve = toFlat(
    loess(x, y, { span, degree, family: iterations > 0 ? 'symmetric' : 'gaussian', iterations }, grid),
  )
  const edf = x.reduce((s, xi, i) => s + robust[i] * localFit(xi, x, y, robust, span, degree).selfWeight, 0)
  return { robust, curve, edf }
}

/** The span-selection criteria of one LOESS fit: effective degrees of freedom ν = tr L, GCV and AICc. */
export type SpanScore = { span: number; edf: number; gcv: number; aicc: number }

/**
 * GCV and the corrected AIC of Hurvich, Simonoff and Tsai (1998) for LOESS without robustness iterations, at each span:
 * GCV = n·RSS/(n − ν)² and AICc = log(RSS/n) + 1 + 2(ν + 1)/(n − ν − 2), with ν the trace of the smoother matrix.
 */
export function spanCriteria(x: number[], y: number[], spans: number[], degree: Degree): SpanScore[] {
  const n = x.length
  return spans.map((span) => {
    const { curve, edf } = loessFit(x, y, x, span, degree, 0)
    const rss = y.reduce((s, yi, i) => s + (yi - curve[i]) ** 2, 0)
    const aicc = n - edf - 2 > 0 ? Math.log(rss / n) + 1 + (2 * (edf + 1)) / (n - edf - 2) : Infinity
    return { span, edf, gcv: (n * rss) / (n - edf) ** 2, aicc }
  })
}
