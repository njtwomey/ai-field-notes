import { linearModel } from 'omai-engine/linear'
import { inv } from 'omai-engine/numerics/linalg'
import { chdtrc, expit } from 'omai-engine/numerics/special'
import { item, matmul, toArray, toFlat, transpose } from 'omai-engine/tensor'
/**
 * Brant's test for inputs of any dimension D: a separate binary logit per cumulative split, the joint covariance of
 * their slopes, and a Wald test that all K − 1 slope vectors are equal, on D(K − 2) degrees of freedom.
 */

type Mat = number[][]

const zeros = (r: number, c: number): Mat => Array.from({ length: r }, () => Array(c).fill(0) as number[])
const mul = (a: Mat, b: Mat): Mat => toArray(matmul(a, b)) as Mat
const inverse = (a: Mat): Mat => toArray(inv(a)) as Mat

/**
 * Binary logistic regression with a small ridge (λ) on the slopes, which keeps the estimates finite when a split
 * separates the data. `x` carries the constant in its first column. Returns the coefficients (intercept first) and the
 * inverse of the penalised information X'WX + λ diag(0, 1, …, 1).
 */
function logit(x: number[][], t: number[], lambda: number) {
  const d = x[0].length
  // scikit-learn's scaling: the mean deviance / 2 plus alpha/2 |w|², so alpha = λ / n matches λ/2 |w|² on the sum.
  const fit = linearModel({ family: 'binomial', alpha: lambda / x.length, solver: 'irls', tol: 1e-10 }).fit({
    x: x.map((xi) => xi.slice(1)),
    y: t,
  })
  const beta = [fit.params.intercept, ...fit.params.coef]
  const p = toFlat(expit(x.map((xi) => xi.reduce((s, v, j) => s + v * beta[j], 0))))
  const h = zeros(d, d)
  for (let j = 1; j < d; j++) h[j][j] += lambda
  x.forEach((xi, i) => {
    const w = p[i] * (1 - p[i])
    for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) h[a][b] += w * xi[a] * xi[b]
  })
  return { beta, cov: inverse(h) }
}

export type BrantResult = { chi2: number; df: number; p: number; slopes: number[][] }

/** Brant's test on inputs `x` (without the constant) and 0-based classes y with K classes. */
export function brantTest(xs: number[][], y: number[], k: number, lambda = 1e-2): BrantResult {
  const x = xs.map((v) => [1, ...v])
  const d = x[0].length
  const splits = Array.from({ length: k - 1 }, (_, j) =>
    logit(
      x,
      y.map((c) => (c > j ? 1 : 0)),
      lambda,
    ),
  )
  const pi = splits.map((s) => toFlat(expit(x.map((xi) => xi.reduce((acc, v, j) => acc + v * s.beta[j], 0)))))
  const D = d - 1
  const size = D * (k - 1)
  // Joint covariance of all the estimates, A⁻¹ B A⁻¹: A⁻¹ is block-diagonal with each fit's inverse information, and B
  // is the empirical covariance of the stacked score contributions. Brant's closed form replaces B by its expectation
  // under the fitted probabilities; the empirical B is positive semi-definite by construction, so the statistic cannot
  // go negative when some split nearly separates the data.
  const full = d * (k - 1)
  const B = zeros(full, full)
  x.forEach((xi, i) => {
    const s = splits.flatMap((_, j) => xi.map((v) => ((y[i] > j ? 1 : 0) - pi[j][i]) * v))
    for (let a = 0; a < full; a++) for (let b = 0; b < full; b++) B[a][b] += s[a] * s[b]
  })
  const Ainv = zeros(full, full)
  splits.forEach((sp, j) => sp.cov.forEach((row, a) => row.forEach((v, b) => (Ainv[j * d + a][j * d + b] = v))))
  const cov = mul(mul(Ainv, B), Ainv)
  const slopeIndex = splits.flatMap((_, j) => Array.from({ length: D }, (_, a) => j * d + 1 + a))
  const sigma = slopeIndex.map((r) => slopeIndex.map((c) => cov[r][c]))
  const slopes = splits.map((s) => s.beta.slice(1))
  const stacked = slopes.flat()
  // Adjacent differences of the slope vectors: D(K − 2) contrasts.
  const C = zeros(D * (k - 2), size)
  for (let j = 0; j < k - 2; j++)
    for (let a = 0; a < D; a++) {
      C[j * D + a][j * D + a] = 1
      C[j * D + a][(j + 1) * D + a] = -1
    }
  const diff = C.map((row) => row.reduce((s, v, i) => s + v * stacked[i], 0))
  const S = mul(mul(C, sigma), toArray(transpose(C)) as Mat)
  const Sinv = inverse(S)
  const chi2 = diff.reduce((s, v, i) => s + v * Sinv[i].reduce((t, w, j) => t + w * diff[j], 0), 0)
  const df = D * (k - 2)
  return { chi2, df, p: item(chdtrc(df, chi2)), slopes }
}
