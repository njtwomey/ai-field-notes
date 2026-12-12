import { softmaxRows } from 'omai-engine/linear'
import { lbfgs } from 'omai-engine/optim'
import {
  add,
  fromStorage,
  logsumexp,
  matmul,
  mul,
  neg,
  reshape,
  square,
  sum,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

/**
 * The adjacent-category logit model, a stand-in for an adjacent mode of the engine's `ordinal` (which has the
 * cumulative and sequential modes only; see OMAI_ENGINE_GAPS.md, ordinal-regression-1). Classes are 0-based: class k
 * has the score a_k = k·η − (θ_0 + … + θ_{k−1}) with η = wᵀx, so log P(y = k + 1)/P(y = k) = η − θ_k and the
 * probabilities are the softmax of the scores. The intercepts θ need no order.
 */

/** The K class scores a_k = k·η − Σ_{j<k} θ_j of one linear predictor η. */
export function adjacentCategoryScores(eta: number, thresholds: ArrayLike<number>): number[] {
  const a = [0]
  let c = 0
  for (let k = 1; k <= thresholds.length; k++) {
    c += thresholds[k - 1]
    a.push(k * eta - c)
  }
  return a
}

/** Class probabilities `[n, K]`, row-major, for linear predictors η: the engine's softmax of the class scores. */
export function adjacentCategoryProbabilities(eta: ArrayLike<number>, thresholds: ArrayLike<number>): Float64Array {
  const k = thresholds.length + 1
  const scores: number[] = []
  for (let i = 0; i < eta.length; i++) scores.push(...adjacentCategoryScores(eta[i], thresholds))
  return softmaxRows(scores, k)
}

export type AdjacentCategoryFit = {
  /** The slopes w, one per feature. */
  coef: number[]
  /** The K − 1 intercepts θ. */
  thresholds: number[]
  /** The weighted log-likelihood at the fit (without the ridge term). */
  logLikelihood: number
  converged: boolean
  iterations: number
}

/**
 * Maximum-likelihood fit of the adjacent-category model by the engine's L-BFGS on an autodiff objective: the weighted
 * negative log-likelihood per unit weight plus a ridge `alpha |w|² / 2` on the slopes, as the engine's `ordinal`.
 *
 * @param x - Features `[n][D]`.
 * @param y - Classes 0 to K − 1.
 * @param k - The number of classes K.
 * @param options - Weights per row (counts, for grouped data) and the ridge `alpha`.
 */
export function fitAdjacentCategory(
  x: number[][],
  y: ArrayLike<number>,
  k: number,
  options: { weights?: ArrayLike<number>; alpha?: number } = {},
): AdjacentCategoryFit {
  const n = x.length
  const dim = n > 0 ? x[0].length : 0
  const p = dim + k - 1
  const weights = options.weights ?? Array.from({ length: n }, () => 1)
  const alpha = options.alpha ?? 0
  const total = Array.from(weights).reduce((a, b) => a + b, 0)
  // Row (i, c) of the design gives a_c(x_i) = Σ_d c·x_id·w_d − Σ_{j<c} θ_j.
  const design = new Float64Array(n * k * p)
  const target = new Float64Array(n * k)
  for (let i = 0; i < n; i++)
    for (let c = 0; c < k; c++) {
      const row = (i * k + c) * p
      for (let d = 0; d < dim; d++) design[row + d] = c * x[i][d]
      for (let j = 0; j < c; j++) design[row + dim + j] = -1
      if (y[i] === c) target[i * k + c] = weights[i] / total
    }
  const Z = fromStorage(design, [n * k, p], 'float64')
  const T = fromStorage(target, [n, k], 'float64')
  const W = fromStorage(
    Float64Array.from(weights, (v) => v / total),
    [n],
    'float64',
  )
  const slopes = fromStorage(
    Float64Array.from({ length: p }, (_, j) => (j < dim ? 1 : 0)),
    [p, 1],
    'float64',
  )
  const objective = (params: unknown) => {
    const theta = reshape(params as Value, [p, 1])
    const scores = reshape(matmul(Z, theta), [n, k])
    const nll = neg(add(sum(mul(T, scores)), neg(sum(mul(W, logsumexp(scores, 1))))))
    return add(nll, mul(sum(square(mul(slopes, theta))), alpha / 2))
  }
  const start = Array.from({ length: p }, (_, j) => (j < dim ? 0 : -1 + (2 * (j - dim)) / Math.max(1, k - 2)))
  const result = lbfgs(objective, start, { gradTol: 1e-8, maxIterations: 500 })
  const u = toFlat(result.x as Value)
  const coef = u.slice(0, dim)
  const thresholds = u.slice(dim)
  let logLikelihood = 0
  for (let i = 0; i < n; i++) {
    const eta = coef.reduce((s, w, d) => s + w * x[i][d], 0)
    const a = adjacentCategoryScores(eta, thresholds)
    const top = Math.max(...a)
    const lse = top + Math.log(a.reduce((s, v) => s + Math.exp(v - top), 0))
    logLikelihood += weights[i] * (a[y[i]] - lse)
  }
  return { coef, thresholds, logLikelihood, converged: result.converged, iterations: result.steps }
}
