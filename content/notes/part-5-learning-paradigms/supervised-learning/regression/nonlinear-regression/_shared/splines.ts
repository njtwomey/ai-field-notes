/**
 * Cubic B-spline bases and penalised least squares for the spline figures of this chapter and the additive-model
 * chapter, composed on omai: the basis is omai's `bspline` (its design matrix), the curvature penalty
 * Ω_jk = ∫ B_j''(x) B_k''(x) dx is omai's exact `derivativePenalty`, and the solves and log-determinants come from
 * `omai-engine/numerics/linalg`. Bases have at most a few dozen columns, so dense solves are enough.
 */
import { bspline } from 'omai-engine/numerics/interpolate'
import { slogdet, solve as linearSolve } from 'omai-engine/numerics/linalg'
import { derivativePenalty } from 'omai-engine/stats/smoothing'
import { item, toArray, toFlat } from 'omai-engine/tensor'

export type Matrix = number[][]

/** Clamped knot vector: each boundary repeated degree + 1 times around the sorted interior knots. */
export function knotVector(interior: number[], lo: number, hi: number, degree = 3): number[] {
  const inner = [...interior].filter((k) => k > lo && k < hi).sort((a, b) => a - b)
  return [...Array(degree + 1).fill(lo), ...inner, ...Array(degree + 1).fill(hi)]
}

/**
 * The design matrix: row i holds the values at xs[i] of all B-splines of the given degree on knot vector t (omai's
 * `bspline` design matrix, by the Cox–de Boor recursion). Outside the base interval the end pieces extend.
 */
export function bsplineDesign(xs: number[], t: number[], degree = 3): Matrix {
  if (xs.length === 0) return []
  const p = t.length - degree - 1
  return toArray(bspline(t, new Array<number>(p).fill(0), degree).designMatrix(xs)) as Matrix
}

/** Values at x of all B-splines of the given degree on knot vector t. */
export const bsplineRow = (x: number, t: number[], degree = 3): number[] => bsplineDesign([x], t, degree)[0]

/** Solve A u = v (omai's `solve`). */
export const solve = (A: Matrix, v: number[]): number[] => Array.from(toFlat(linearSolve(A, v)))

/** log |A| (omai's `slogdet`). */
export const logDet = (A: Matrix): number => item(slogdet(A).logabsdet)

export type Basis = {
  knots: number[]
  degree: number
  /** n × p design matrix. */
  B: Matrix
  /** Bᵀ B. */
  BtB: Matrix
  /** Roughness penalty Ω. */
  omega: Matrix
}

export type Smoother = Basis & {
  lambda: number
  /** Bᵀ B + λ Ω. */
  A: Matrix
  /** Effective degrees of freedom: the trace of the smoother matrix S = B A⁻¹ Bᵀ. */
  edf: number
}

/** Cubic B-spline basis on inputs x with the given interior knots, and its curvature penalty. */
export function makeBasis(x: number[], interior: number[], lo: number, hi: number): Basis {
  const degree = 3
  const knots = knotVector(interior, lo, hi, degree)
  const B = bsplineDesign(x, knots, degree)
  const p = knots.length - degree - 1
  const BtB: Matrix = Array.from({ length: p }, (_, j) =>
    Array.from({ length: p }, (_, k) => B.reduce((s, row) => s + row[j] * row[k], 0)),
  )
  return { knots, degree, B, BtB, omega: toArray(derivativePenalty(knots, degree, 2)) as Matrix }
}

/** The penalised smoother for smoothing parameter λ ≥ 0. */
export function penalise(basis: Basis, lambda: number): Smoother {
  const { BtB, omega } = basis
  // A tiny ridge keeps A invertible when a knot span holds no data.
  const A = BtB.map((row, j) => row.map((v, k) => v + lambda * omega[j][k] + (j === k ? 1e-9 : 0)))
  // tr(B A⁻¹ Bᵀ) = tr(A⁻¹ BᵀB).
  const M = toArray(linearSolve(A, BtB)) as Matrix
  const edf = M.reduce((s, row, k) => s + row[k], 0)
  return { ...basis, lambda, A, edf }
}

/** Penalised cubic regression spline on inputs x with the given interior knots and smoothing parameter λ. */
export function makeSmoother(x: number[], interior: number[], lo: number, hi: number, lambda: number): Smoother {
  return penalise(makeBasis(x, interior, lo, hi), lambda)
}

/** Fit the smoother to responses y: coefficients and fitted values at the training inputs. */
export function smooth(s: Smoother, y: number[]): { coef: number[]; fitted: number[] } {
  const p = s.A.length
  const Bty = Array.from({ length: p }, (_, j) => s.B.reduce((acc, row, i) => acc + row[j] * y[i], 0))
  const coef = solve(s.A, Bty)
  return { coef, fitted: s.B.map((row) => row.reduce((acc, b, j) => acc + b * coef[j], 0)) }
}

/** Evaluate the fitted spline at new inputs (omai's `bspline` with the fitted coefficients). */
export function evaluate(s: Smoother, coef: number[], xs: number[]): number[] {
  if (xs.length === 0) return []
  return Array.from(toFlat(bspline(s.knots, coef, s.degree).evaluate(xs)))
}
