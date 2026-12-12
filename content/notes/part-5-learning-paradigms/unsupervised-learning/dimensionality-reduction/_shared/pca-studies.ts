/**
 * Data and helpers for the notes on randomised, incremental and sparse PCA, composed from engine calls.
 *
 * - `lowRankPlusNoise`: an n × d matrix with a chosen singular spectrum (Haar-random singular vectors from omai's
 *   `haarOrthogonal`) plus Gaussian noise: a fast decay over the first `rank` values and a flat noise floor.
 * - `subspaceAngles`: stands in for a missing engine function (scipy.linalg.subspace_angles; see
 *   OMAI_ENGINE_GAPS.md, dimensionality-reduction-1): the principal angles between two spans, from the singular
 *   values (`svdvals`) of Q_Aᵀ Q_B after orthonormalising both by `qr`.
 * - `ojaSubspace`: stands in for a missing engine function (Oja's subspace rule, streaming PCA; see
 *   OMAI_ENGINE_GAPS.md): one stochastic step W ← W + η (x − W y) yᵀ, y = Wᵀx, per row, re-orthonormalised by `qr`
 *   after each batch.
 * - `hiddenFactors`: the three-factor example of Zou, Hastie and Tibshirani for sparse PCA.
 */
import { haarOrthogonal, qr, svdvals } from 'omai-engine/numerics/linalg'
import { keyFromPath, normal } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** Matrices are arrays of rows. */
export type Rows = number[][]

/**
 * An n × d matrix U diag(σ) Vᵀ + noise E with σ_j = scale · decay^(j−1) for j ≤ rank (and 0 beyond), Haar-random
 * orthonormal U and V, and E with independent N(0, noise²) entries.
 */
export function lowRankPlusNoise(
  seed: number,
  {
    n = 200,
    d = 120,
    rank = 10,
    scale = 20,
    decay = 0.8,
    noise = 0.1,
  }: { n?: number; d?: number; rank?: number; scale?: number; decay?: number; noise?: number } = {},
): Rows {
  const u = toArray(haarOrthogonal(keyFromPath(0, 'low-rank', seed, 1), n, rank)) as Rows
  const v = toArray(haarOrthogonal(keyFromPath(0, 'low-rank', seed, 2), d, rank)) as Rows
  const e = toFlat(normal(keyFromPath(0, 'low-rank', seed, 3), [n * d]))
  const sigma = Array.from({ length: rank }, (_, j) => scale * decay ** j)
  return u.map((ui, i) =>
    v.map((vj, j) => ui.reduce((s, uik, k) => s + uik * sigma[k] * vj[k], 0) + noise * e[i * d + j]),
  )
}

/** Columns of a rows matrix given as k rows of length d (components), as a d × k matrix. */
const columns = (rows: Rows): Rows => rows[0].map((_, j) => rows.map((r) => r[j]))

/**
 * Principal angles in radians, smallest first, between the spans of two sets of d-vectors given as rows (k × d and
 * l × d). Each set is orthonormalised by QR first, so any basis of the span will do.
 */
export function subspaceAngles(a: Rows, b: Rows): number[] {
  const qa = toArray(qr(columns(a)).q) as Rows
  const qb = toArray(qr(columns(b)).q) as Rows
  const m = columns(qa).map((ca) => columns(qb).map((cb) => ca.reduce((s, v, i) => s + v * cb[i], 0)))
  return Array.from(toFlat(svdvals(m))).map((c) => Math.acos(Math.min(1, Math.max(-1, c))))
}

/** Each column of x minus its mean. */
export const centre = (x: Rows): Rows => {
  const m = x[0].map((_, j) => x.reduce((s, r) => s + r[j], 0) / x.length)
  return x.map((r) => r.map((v, j) => v - m[j]))
}

/**
 * Oja's subspace rule on rows already centred: from W₀ (d × k, orthonormal columns given as k rows of length d), for
 * each row x in order, y = Wᵀx and W ← W + η (x − W y) yᵀ; after each batch of rows the columns are
 * re-orthonormalised by QR and recorded.
 *
 * @param x - Centred rows, n × d.
 * @param start - k starting directions as rows of length d.
 * @param rate - The step η.
 * @param batches - [start, end) row ranges, in order.
 * @returns The k directions (as rows) after each batch, stopping early at the first batch where W diverged.
 */
export function ojaSubspace(
  x: Rows,
  start: Rows,
  rate: number,
  batches: readonly (readonly [number, number])[],
): Rows[] {
  const k = start.length
  let w: Rows = columns(start)
  const out: Rows[] = []
  for (const [lo, hi] of batches) {
    for (let i = lo; i < hi; i++) {
      const xi = x[i]
      // Oja's subspace rule: W ← W + η (x − W y) yᵀ with y = Wᵀx, which keeps W close to orthonormal.
      const y = Array.from({ length: k }, (_, c) => xi.reduce((s, v, f) => s + v * w[f][c], 0))
      w = w.map((row, f) => {
        const r = xi[f] - row.reduce((s, v, c) => s + v * y[c], 0)
        return row.map((v, c) => v + rate * r * y[c])
      })
    }
    // A step too large for the data makes W blow up: stop recording there.
    if (!w.every((row) => row.every(Number.isFinite))) break
    w = toArray(qr(w).q) as Rows
    out.push(columns(w))
  }
  return out
}

/**
 * Two hidden factors with graded loadings: x_j = 3 a_j z₁ + 2 b_j z₂ + 0.5 ε_j for eight features, with
 * a = (1, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0) and b = (0, 0, 0, 0.2, 0.4, 0.6, 0.8, 1), z₁, z₂ and ε_j independent
 * N(0, 1). The first principal component loads on every feature with weights that fall off, so a growing sparsity
 * penalty removes them one at a time. n rows of 8 features.
 */
export function gradedFactors(seed: number, n = 500): Rows {
  const a = [1, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0]
  const b = [0, 0, 0, 0.2, 0.4, 0.6, 0.8, 1]
  const z = toFlat(normal(keyFromPath(0, 'graded-factors', seed, 1), [n * 2]))
  const e = toFlat(normal(keyFromPath(0, 'graded-factors', seed, 2), [n * 8]))
  return Array.from({ length: n }, (_, i) =>
    a.map((aj, j) => 3 * aj * z[2 * i] + 2 * b[j] * z[2 * i + 1] + 0.5 * e[8 * i + j]),
  )
}

/**
 * The example of Zou, Hastie and Tibshirani (2006): hidden factors V₁ ~ N(0, 290), V₂ ~ N(0, 300) and
 * V₃ = −0.3 V₁ + 0.925 V₂ + ε, ε ~ N(0, 1); ten observed features X₁…X₄ = V₁ + εᵢ, X₅…X₈ = V₂ + εᵢ and
 * X₉, X₁₀ = V₃ + εᵢ with εᵢ ~ N(0, 1) independent. n rows of 10 features.
 */
export function hiddenFactors(seed: number, n = 500): Rows {
  const z = toFlat(normal(keyFromPath(0, 'hidden-factors', seed, 1), [n * 3]))
  const e = toFlat(normal(keyFromPath(0, 'hidden-factors', seed, 2), [n * 10]))
  return Array.from({ length: n }, (_, i) => {
    const v1 = Math.sqrt(290) * z[3 * i]
    const v2 = Math.sqrt(300) * z[3 * i + 1]
    const v3 = -0.3 * v1 + 0.925 * v2 + z[3 * i + 2]
    const f = [v1, v1, v1, v1, v2, v2, v2, v2, v3, v3]
    return f.map((v, j) => v + e[10 * i + j])
  })
}
