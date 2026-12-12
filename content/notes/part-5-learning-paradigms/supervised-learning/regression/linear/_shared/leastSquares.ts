/**
 * Least squares three ways, on omai: the normal equations (form XᵀX and solve with `solve`), Householder QR (`qr`,
 * then `solveTriangular` on R w = Qᵀy) and the SVD pseudoinverse (`pinv`). The solver-accuracy figure fits
 * polynomial designs of rising degree whose exact coefficients are known, so each solver's rounding error can be read
 * off against the condition number of X (`cond`).
 */
import { cond, pinv, qr, solve, solveTriangular } from 'omai-engine/numerics/linalg'
import { item, matmul, toFlat, transpose } from 'omai-engine/tensor'

export type Solver = 'normal' | 'qr' | 'svd'

/** The least-squares coefficients of X w ≈ y by one solver. */
export function leastSquares(x: number[][], y: number[], solver: Solver): number[] {
  if (solver === 'normal') return toFlat(solve(matmul(transpose(x), x), matmul(transpose(x), y)))
  if (solver === 'qr') {
    const { q, r } = qr(x)
    return toFlat(solveTriangular(r, matmul(transpose(q), y)))
  }
  return toFlat(matmul(pinv(x), y))
}

export interface SolverAccuracyRow {
  degree: number
  /** Condition number of the design X. */
  condition: number
  /** log₁₀ of the root-mean-square coefficient error of each solver (floored at 10⁻¹⁷). */
  error: Record<Solver, number>
}

/**
 * Fit y = 1 + t + t² + … + t^k exactly (no noise) at n equally spaced t on [lo, hi] with the monomial design
 * [1, t, …, t^k], for k = 1 … maxDegree. Every coefficient is 1, so any error is rounding.
 */
export function solverAccuracy(n: number, maxDegree: number, lo: number, hi: number): SolverAccuracyRow[] {
  const t = Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))
  return Array.from({ length: maxDegree }, (_, m) => {
    const degree = m + 1
    const x = t.map((ti) => Array.from({ length: degree + 1 }, (_, j) => ti ** j))
    const y = x.map((row) => row.reduce((a, v) => a + v, 0))
    const rms = (w: number[]) => Math.sqrt(w.reduce((a, v) => a + (v - 1) ** 2, 0) / w.length)
    const log = (w: number[]) => Math.log10(Math.max(rms(w), 1e-17))
    return {
      degree,
      condition: item(cond(x)),
      error: {
        normal: log(leastSquares(x, y, 'normal')),
        qr: log(leastSquares(x, y, 'qr')),
        svd: log(leastSquares(x, y, 'svd')),
      },
    }
  })
}
