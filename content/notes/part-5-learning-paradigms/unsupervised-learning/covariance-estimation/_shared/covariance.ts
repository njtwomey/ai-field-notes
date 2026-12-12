/**
 * Figure helpers for the covariance-estimation notes, composed from omai-engine: Gaussian samples with a given
 * covariance, sample covariances and spectra, spectral-norm errors and confidence ellipses. Thresholding, POET, Tyler's
 * scatter and minimum-variance portfolios are the engine's (`regulariseCovariance`, `poetCovariance`, `tylerScatter`,
 * `minimumVarianceWeights`, `portfolioRisk` in `omai-engine/covariance`).
 */
import { eigenSpectrum } from 'omai-engine/covariance'
import { multivariateNormal } from 'omai-engine/dists'
import { norm } from 'omai-engine/numerics/linalg'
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
/** The rules of the thresholding figure (a subset of the engine's `RegulariseRule`). */
export type SparsifyRule = 'hard' | 'soft' | 'band' | 'taper'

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
