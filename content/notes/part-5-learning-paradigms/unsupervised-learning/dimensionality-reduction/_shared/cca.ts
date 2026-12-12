/**
 * Regularised canonical correlation analysis for the CCA note, composed from engine linear algebra, and the paired
 * views it is shown on.
 *
 * - `regularisedCca`, `ccaFromCovariances`: stand in for a missing engine option (see OMAI_ENGINE_GAPS.md,
 *   dimensionality-reduction-1): omai's `cca` (NIPALS) and `canonicalCorrelations` have no ridge. With
 *   C_xx + κI and C_yy + κI in place of the covariances, the directions are W_x u_j and W_y v_j where
 *   W = (C + κI)^{-1/2} (by `eigh`) and u_j, v_j are the singular vectors (`svd`) of W_x C_xy W_y.
 * - `pairedViews`: two views of the same items that share one latent signal, each with a louder nuisance factor of
 *   its own, so that PCA of either view misses the shared signal.
 */
import { eigh, svd } from 'omai-engine/numerics/linalg'
import { keyFromPath, normal } from 'omai-engine/random'
import { cov } from 'omai-engine/stats'
import { toArray, toFlat } from 'omai-engine/tensor'

/** Matrices are arrays of rows. */
export type Rows = number[][]

/** Canonical pairs, strongest first. */
export interface CcaPairs {
  /** a_j as rows: a[j] is the j-th direction for x, scaled so that a_jᵀ C_xx a_j = 1 (unregularised C_xx). */
  a: Rows
  /** b_j as rows, scaled so that b_jᵀ C_yy b_j = 1. */
  b: Rows
  /** The singular values of W_x C_xy W_y: the canonical correlations when κ = 0. */
  singularValues: number[]
  /** The correlation of a_jᵀx and b_jᵀy under the unregularised covariances (equal to the above when κ = 0). */
  correlations: number[]
}

const matmul = (a: Rows, b: Rows): Rows => a.map((r) => b[0].map((_, j) => r.reduce((s, v, k) => s + v * b[k][j], 0)))
const transpose = (a: Rows): Rows => a[0].map((_, j) => a.map((r) => r[j]))
const quad = (v: number[], c: Rows, w: number[]) =>
  v.reduce((s, vi, i) => s + vi * c[i].reduce((t, cij, j) => t + cij * w[j], 0), 0)

/** (C + κI)^{-1/2} from the symmetric eigendecomposition, eigenvalues floored at 1e-12. */
function inverseRoot(c: Rows, kappa: number): Rows {
  const { eigenvalues, eigenvectors } = eigh(c.map((r, i) => r.map((v, j) => v + (i === j ? kappa : 0))))
  const w = toFlat(eigenvalues)
  const v = toArray(eigenvectors) as Rows
  return v.map((_, i) =>
    v.map((_, j) => v[i].reduce((s, vik, k) => s + (vik * v[j][k]) / Math.sqrt(Math.max(w[k], 1e-12)), 0)),
  )
}

/**
 * Canonical pairs from covariance blocks, with ridge κ ≥ 0 added to C_xx and C_yy.
 *
 * @param cxx - C_xx, p × p.
 * @param cyy - C_yy, q × q.
 * @param cxy - C_xy, p × q.
 * @param kappa - The ridge κ.
 * @returns The min(p, q) pairs, strongest first.
 */
export function ccaFromCovariances(cxx: Rows, cyy: Rows, cxy: Rows, kappa = 0): CcaPairs {
  const wx = inverseRoot(cxx, kappa)
  const wy = inverseRoot(cyy, kappa)
  const { u, s, vh } = svd(matmul(matmul(wx, cxy), wy))
  const U = toArray(u) as Rows
  const V = transpose(toArray(vh) as Rows)
  const sv = Array.from(toFlat(s))
  const k = sv.length
  const a: Rows = []
  const b: Rows = []
  const correlations: number[] = []
  for (let j = 0; j < k; j++) {
    let aj = wx.map((r) => r.reduce((t, v, i) => t + v * U[i][j], 0))
    let bj = wy.map((r) => r.reduce((t, v, i) => t + v * V[i][j], 0))
    const sa = Math.sqrt(quad(aj, cxx, aj))
    const sb = Math.sqrt(quad(bj, cyy, bj))
    aj = aj.map((v) => v / sa)
    bj = bj.map((v) => v / sb)
    // Signs: make the pair's covariance positive.
    const c = quad(aj, cxy, bj)
    if (c < 0) bj = bj.map((v) => -v)
    a.push(aj)
    b.push(bj)
    correlations.push(Math.abs(c))
  }
  return { a, b, singularValues: sv, correlations }
}

/** Means of the columns. */
export const columnMeans = (x: Rows): number[] => x[0].map((_, j) => x.reduce((s, r) => s + r[j], 0) / x.length)

/** The cross-covariance of x and y (divisor n). */
function crossCov(x: Rows, y: Rows): Rows {
  const mx = columnMeans(x)
  const my = columnMeans(y)
  return mx.map((_, i) => my.map((_, j) => x.reduce((s, r, t) => s + (r[i] - mx[i]) * (y[t][j] - my[j]), 0) / x.length))
}

/**
 * Regularised CCA of two views of the same n items: the covariances (divisor n, from omai's `cov`) with ridge κ.
 *
 * @param x - View one, n × p.
 * @param y - View two, n × q.
 * @param kappa - The ridge κ ≥ 0 (κ = 0 is plain CCA).
 * @returns The pairs and the means used for centring.
 */
export function regularisedCca(x: Rows, y: Rows, kappa = 0): CcaPairs & { xMean: number[]; yMean: number[] } {
  const cxx = toArray(cov(x, undefined, { rowvar: false, ddof: 0 })) as Rows
  const cyy = toArray(cov(y, undefined, { rowvar: false, ddof: 0 })) as Rows
  return { ...ccaFromCovariances(cxx, cyy, crossCov(x, y), kappa), xMean: columnMeans(x), yMean: columnMeans(y) }
}

/** The sample correlation of the scores (x − x̄)ᵀa and (y − ȳ)ᵀb on any items, with the means given. */
export function scoreCorrelation(x: Rows, y: Rows, a: number[], b: number[], xMean: number[], yMean: number[]): number {
  const u = x.map((r) => r.reduce((s, v, i) => s + (v - xMean[i]) * a[i], 0))
  const v = y.map((r) => r.reduce((s, w, i) => s + (w - yMean[i]) * b[i], 0))
  const mu = u.reduce((s, t) => s + t, 0) / u.length
  const mv = v.reduce((s, t) => s + t, 0) / v.length
  let suv = 0
  let suu = 0
  let svv = 0
  for (let i = 0; i < u.length; i++) {
    suv += (u[i] - mu) * (v[i] - mv)
    suu += (u[i] - mu) ** 2
    svv += (v[i] - mv) ** 2
  }
  return suv / Math.sqrt(suu * svv)
}

/** Two views x ∈ ℝ^p, y ∈ ℝ^q of the same items, and the shared latent z. */
export interface PairedViews {
  x: Rows
  y: Rows
  z: number[]
}

/** The unit directions of `pairedViews`: signal s and nuisance m in each view. */
function viewDirections(dims?: { p: number; q: number }) {
  const unit = (v: number[]) => {
    const r = Math.hypot(...v)
    return v.map((t) => t / r)
  }
  const angle = (deg: number) => [Math.cos((deg * Math.PI) / 180), Math.sin((deg * Math.PI) / 180)]
  const drawn = (name: number, size: number) =>
    unit(Array.from(toFlat(normal(keyFromPath(0, 'paired-views', 'directions', name, size), [size]))))
  if (!dims) return { sx: angle(60), mx: [1, 0], sy: angle(150), my: [0, 1] }
  return { sx: drawn(1, dims.p), mx: drawn(2, dims.p), sy: drawn(3, dims.q), my: drawn(4, dims.q) }
}

/**
 * n items with a shared latent z ~ N(0, 1) and one nuisance factor per view, both N(0, 1):
 * x = 0.8 z s_x + 1.5 w_x m_x + 0.3 ε_x and y = 0.8 z s_y + 1.5 w_y m_y + 0.3 ε_y. In two dimensions the signal
 * directions are s_x at 60° and s_y at 150°, the nuisance directions m_x horizontal and m_y vertical. In p and q
 * dimensions (`dims` given) s and m are fixed unit vectors drawn once, the same for every seed.
 */
export function pairedViews(seed: number, n: number, dims?: { p: number; q: number }): PairedViews {
  const p = dims?.p ?? 2
  const q = dims?.q ?? 2
  const { sx, mx, sy, my } = viewDirections(dims)
  const draw = (path: number, size: number) =>
    Array.from(toFlat(normal(keyFromPath(0, 'paired-views', seed, path), [size])))
  const z = draw(1, n)
  const wx = draw(2, n)
  const wy = draw(3, n)
  const ex = draw(4, n * p)
  const ey = draw(5, n * q)
  const x = z.map((zi, i) => sx.map((s, j) => 0.8 * zi * s + 1.5 * wx[i] * mx[j] + 0.3 * ex[i * p + j]))
  const y = z.map((zi, i) => sy.map((s, j) => 0.8 * zi * s + 1.5 * wy[i] * my[j] + 0.3 * ey[i * q + j]))
  return { x, y, z }
}

/** The population covariance blocks of `pairedViews`: C_xx = 0.64 s sᵀ + 2.25 m mᵀ + 0.09 I, C_xy = 0.64 s_x s_yᵀ. */
export function pairedViewsCovariances(dims?: { p: number; q: number }): { cxx: Rows; cyy: Rows; cxy: Rows } {
  const { sx, mx, sy, my } = viewDirections(dims)
  const block = (s: number[], m: number[]) =>
    s.map((si, i) => s.map((sj, j) => 0.64 * si * sj + 2.25 * m[i] * m[j] + (i === j ? 0.09 : 0)))
  return { cxx: block(sx, mx), cyy: block(sy, my), cxy: sx.map((si) => sy.map((sj) => 0.64 * si * sj)) }
}
