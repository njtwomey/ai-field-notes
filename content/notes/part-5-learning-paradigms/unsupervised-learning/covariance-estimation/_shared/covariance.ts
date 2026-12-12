/**
 * Figure helpers for the covariance-estimation notes, composed from omai-engine: Gaussian samples with a given
 * covariance, sample covariances and spectra, spectral-norm errors, confidence ellipses and minimum-variance
 * portfolios. Three general methods the engine does not have yet stand in here (see OMAI_ENGINE_GAPS.md,
 * covariance-estimation-1): `thresholdCovariance` (hard and soft thresholding, banding and tapering),
 * `poetCovariance` (principal orthogonal complement thresholding) and `tylerScatter` (Tyler's M-estimator).
 */
import { eigenSpectrum, type EigenSpectrum } from 'omai-engine/covariance'
import { chi2, multivariateNormal } from 'omai-engine/dists'
import { norm, solve } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, matmul, toArray, toFlat, transpose } from 'omai-engine/tensor'

/** A dense matrix as rows. */
export type Matrix = number[][]

/** The p × p AR(1) covariance ρ^|i−j|: unit variances, correlations that decay geometrically with the lag. */
export const ar1Covariance = (p: number, rho: number): Matrix =>
  Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => rho ** Math.abs(i - j)))

/** A factor model of asset returns: loadings, idiosyncratic variances and the covariance BBᵀ + Ψ they imply. */
export interface FactorModel {
  /** The p × k loadings B. */
  readonly loadings: Matrix
  /** The idiosyncratic variances, the diagonal of Ψ. */
  readonly idiosyncratic: number[]
  readonly covariance: Matrix
}

/**
 * Three factors for `p` assets, seeded: a market factor with loadings 1 + 0.3z and two style factors with loadings 0.5z
 * (z standard normal), unit factor variances, and idiosyncratic variances uniform on [0.5, 1.5].
 */
export function threeFactorModel(p: number, seed: number): FactorModel {
  const g = new Generator(keyFromPath(0, seed))
  const z = toArray(g.normal([p, 3])) as Matrix
  const u = toFlat(g.uniform([p]))
  const loadings = z.map((r) => [1 + 0.3 * r[0], 0.5 * r[1], 0.5 * r[2]])
  const idiosyncratic = u.map((v) => 0.5 + v)
  const covariance = loadings.map((bi, i) =>
    loadings.map((bj, j) => bi.reduce((s, v, k) => s + v * bj[k], 0) + (i === j ? idiosyncratic[i] : 0)),
  )
  return { loadings, idiosyncratic, covariance }
}

/** n rows drawn from N(0, covariance), seeded. */
export function gaussianRows(seed: number, n: number, covariance: Matrix): Matrix {
  const p = covariance.length
  const mvn = multivariateNormal(new Array<number>(p).fill(0), { covariance })
  return toArray(mvn.sample(keyFromPath(0, seed), [n])) as Matrix
}

/** n rows of p independent standard normal entries, seeded. */
export const standardNormalRows = (seed: number, n: number, p: number): Matrix =>
  toArray(new Generator(keyFromPath(0, seed)).normal([n, p])) as Matrix

/**
 * The sample covariance (1/n) Σ (xᵢ − x̄)(xᵢ − x̄)ᵀ, the maximum-likelihood estimate. With `centred` the mean is known to
 * be zero and is not subtracted. One matrix product on the engine, fast enough for a 300 × 150 sample on every drag.
 */
export function sampleCovariance(x: Matrix, centred = false): Matrix {
  const n = x.length
  const p = x[0]?.length ?? 0
  const mean = new Array<number>(p).fill(0)
  if (!centred) for (const row of x) for (let j = 0; j < p; j++) mean[j] += row[j] / n
  const xc = x.map((row) => row.map((v, j) => v - mean[j]))
  const s = toArray(matmul(transpose(xc), xc)) as Matrix
  return s.map((row) => row.map((v) => v / n))
}

/** Eigenvalues of a symmetric matrix, largest first (omai's `eigenSpectrum`). */
export const eigenvalues = (a: Matrix): number[] => eigenSpectrum(a).eigenvalues

/** The spectral (operator) norm ‖a − b‖₂, the largest absolute eigenvalue of the difference. */
export const spectralDistance = (a: Matrix, b: Matrix): number =>
  item(
    norm(
      a.map((row, i) => row.map((v, j) => v - b[i][j])),
      2,
    ),
  )

/** The squared Frobenius distance divided by p, the loss Ledoit and Wolf use. */
export const scaledFrobenius = (a: Matrix, b: Matrix): number =>
  a.reduce((s, row, i) => s + row.reduce((t, v, j) => t + (v - b[i][j]) ** 2, 0), 0) / a.length

/** How a covariance matrix is made sparse: by entry size, or by distance from the diagonal. */
export type SparsifyRule = 'hard' | 'soft' | 'band' | 'taper'

/**
 * Thresholding, banding and tapering of a covariance matrix (Bickel and Levina 2008; Rothman, Levina and Zhu 2009; Cai,
 * Zhang and Zhou 2010). The diagonal is always kept.
 * - `hard`: an off-diagonal entry with |sᵢⱼ| ≤ `level` becomes 0; the others are kept.
 * - `soft`: every off-diagonal entry moves `level` toward 0, stopping at 0: sgn(sᵢⱼ) max(|sᵢⱼ| − level, 0).
 * - `band`: entries with |i − j| > `level` (an integer bandwidth k) become 0.
 * - `taper`: entries are weighted by 1 for |i − j| ≤ k/2, 2 − 2|i − j|/k between k/2 and k, and 0 beyond k.
 * Stands in for a missing engine function (OMAI_ENGINE_GAPS.md, covariance-estimation-1: `covarianceThreshold`).
 */
export function thresholdCovariance(s: Matrix, rule: SparsifyRule, level: number): Matrix {
  return s.map((row, i) =>
    row.map((v, j) => {
      if (i === j) return v
      const lag = Math.abs(i - j)
      if (rule === 'hard') return Math.abs(v) > level ? v : 0
      if (rule === 'soft') return Math.sign(v) * Math.max(Math.abs(v) - level, 0)
      if (rule === 'band') return lag <= level ? v : 0
      const w = lag <= level / 2 ? 1 : lag < level ? 2 - (2 * lag) / level : 0
      return w * v
    }),
  )
}

/** The parts of a POET estimate: the low-rank factor part, the thresholded residual and their sum. */
export interface Poet {
  readonly covariance: Matrix
  readonly lowRank: Matrix
  readonly residual: Matrix
}

/**
 * POET, principal orthogonal complement thresholding (Fan, Liao and Mincheva 2013): the top `factors` principal
 * components of the sample covariance s, Σₖ λₖ vₖvₖᵀ, plus the residual s − Σₖ λₖ vₖvₖᵀ with its off-diagonal entries
 * soft-thresholded on the correlation scale, |rᵢⱼ| / √(rᵢᵢ rⱼⱼ) moved `threshold` toward 0. A threshold of 1 keeps only
 * the residual diagonal (the strict factor model); 0 keeps the sample covariance. Stands in for a missing engine function
 * (OMAI_ENGINE_GAPS.md, covariance-estimation-1: `poetCovariance`).
 */
export function poetCovariance(
  s: Matrix,
  factors: number,
  threshold: number,
  spectrum: EigenSpectrum = eigenSpectrum(s),
): Poet {
  const p = s.length
  const { eigenvalues: values, eigenvectors: vectors } = spectrum
  const lowRank = Array.from({ length: p }, (_, i) =>
    Array.from({ length: p }, (_, j) => {
      let sum = 0
      for (let k = 0; k < Math.min(factors, p); k++) sum += values[k] * vectors[k][i] * vectors[k][j]
      return sum
    }),
  )
  const r = s.map((row, i) => row.map((v, j) => v - lowRank[i][j]))
  const residual = r.map((row, i) =>
    row.map((v, j) => {
      if (i === j) return v
      const scale = Math.sqrt(Math.max(r[i][i] * r[j][j], 0))
      if (scale === 0) return 0
      return Math.sign(v) * Math.max(Math.abs(v) / scale - threshold, 0) * scale
    }),
  )
  return { covariance: lowRank.map((row, i) => row.map((v, j) => v + residual[i][j])), lowRank, residual }
}

/** The coordinate-wise median of the rows: a location with a 50% breakdown point. */
export function coordinateMedian(x: Matrix): number[] {
  const p = x[0]?.length ?? 0
  return Array.from({ length: p }, (_, j) => {
    const c = x.map((row) => row[j]).sort((a, b) => a - b)
    const m = c.length >> 1
    return c.length % 2 ? c[m] : (c[m - 1] + c[m]) / 2
  })
}

/** Tyler's scatter with the iterations it took. */
export interface TylerScatter {
  readonly location: number[]
  readonly covariance: Matrix
  readonly iterations: number
}

/**
 * Tyler's M-estimator of scatter (Tyler 1987) about a fixed location μ: the fixed point of
 * V ← (p/n) Σᵢ (xᵢ − μ)(xᵢ − μ)ᵀ / ((xᵢ − μ)ᵀ V⁻¹ (xᵢ − μ)), normalised to trace p at every step. Each point counts
 * through its direction only, so a far point weighs no more than a near one. Tyler's V fixes the shape, not the size:
 * it is rescaled so that the median squared Mahalanobis distance equals the median of χ²ₚ, which makes it consistent
 * for Gaussian data. Stands in for a missing engine function (OMAI_ENGINE_GAPS.md, covariance-estimation-1:
 * `tylerScatter`).
 */
export function tylerScatter(
  x: Matrix,
  location: number[],
  options: { tol?: number; maxIter?: number } = {},
): TylerScatter {
  const { tol = 1e-8, maxIter = 200 } = options
  const p = location.length
  const z = x.map((row) => row.map((v, j) => v - location[j])).filter((row) => row.some((v) => v !== 0))
  const n = z.length
  let v: Matrix = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => (i === j ? 1 : 0)))
  const distances = (m: Matrix): number[] => {
    const w = toArray(solve(m, transpose(z))) as Matrix
    return z.map((row, i) => row.reduce((s, zj, j) => s + zj * w[j][i], 0))
  }
  let iterations = 0
  for (; iterations < maxIter; iterations++) {
    const d = distances(v)
    const next: Matrix = Array.from({ length: p }, () => new Array<number>(p).fill(0))
    z.forEach((row, i) => {
      for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) next[a][b] += ((p / n) * (row[a] * row[b])) / d[i]
    })
    const tr = next.reduce((s, row, a) => s + row[a], 0)
    const scaled = next.map((row) => row.map((u) => (u * p) / tr))
    const change = scaled.reduce((s, row, a) => s + row.reduce((t, u, b) => t + Math.abs(u - v[a][b]), 0), 0)
    v = scaled
    if (change < tol) break
  }
  const d = distances(v).sort((a, b) => a - b)
  const medianD = d.length % 2 ? d[d.length >> 1] : (d[(d.length >> 1) - 1] + d[d.length >> 1]) / 2
  const target = item(chi2(p).ppf(0.5))
  const c = medianD / target
  return { location, covariance: v.map((row) => row.map((u) => u * c)), iterations }
}

/**
 * The boundary of the ellipse (x − μ)ᵀ Σ⁻¹ (x − μ) = r² of a 2 × 2 covariance, as closed x and y arrays.
 *
 * @param location - The centre μ.
 * @param covariance - The 2 × 2 covariance Σ.
 * @param r2 - The squared radius, e.g. the 0.975 quantile of χ²₂ (7.38) for a 97.5% region.
 * @param k - Points on the boundary.
 */
export function ellipse(
  location: readonly number[],
  covariance: Matrix,
  r2: number,
  k = 96,
): { x: number[]; y: number[] } {
  const { eigenvalues: values, eigenvectors: vectors } = eigenSpectrum(covariance)
  const a = Math.sqrt(Math.max(values[0], 0) * r2)
  const b = Math.sqrt(Math.max(values[1], 0) * r2)
  const [u, w] = vectors
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i <= k; i++) {
    const t = (2 * Math.PI * i) / k
    x.push(location[0] + a * Math.cos(t) * u[0] + b * Math.sin(t) * w[0])
    y.push(location[1] + a * Math.cos(t) * u[1] + b * Math.sin(t) * w[1])
  }
  return { x, y }
}

/** The angle in degrees, in (−90, 90], of the major axis of a 2 × 2 covariance. */
export function majorAxisAngle(covariance: Matrix): number {
  const [u] = eigenSpectrum(covariance).eigenvectors
  let deg = (Math.atan2(u[1], u[0]) * 180) / Math.PI
  if (deg <= -90) deg += 180
  if (deg > 90) deg -= 180
  return deg
}

/** The global minimum-variance portfolio Σ⁻¹1 / 1ᵀΣ⁻¹1 of a covariance estimate (null when it is singular). */
export function minimumVarianceWeights(covariance: Matrix): number[] | null {
  const p = covariance.length
  const ev = eigenvalues(covariance)
  if (!(ev[p - 1] > 1e-10 * ev[0])) return null
  const w = toFlat(solve(covariance, new Array<number>(p).fill(1)))
  const total = w.reduce((s, v) => s + v, 0)
  return w.map((v) => v / total)
}

/** The standard deviation √(wᵀΣw) of a portfolio under a covariance. */
export function portfolioRisk(w: readonly number[], covariance: Matrix): number {
  let s = 0
  for (let i = 0; i < w.length; i++) for (let j = 0; j < w.length; j++) s += w[i] * covariance[i][j] * w[j]
  return Math.sqrt(s)
}
