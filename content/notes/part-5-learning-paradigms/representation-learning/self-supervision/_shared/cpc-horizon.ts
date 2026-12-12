/**
 * Exact linear-Gaussian answers for the contrastive-predictive-coding horizon figure. The signal is
 * x_t = s_t + f_t + e_t: a slow AR(1) component s, a fast AR(1) component f and white noise e, independent and each
 * scaled to a chosen variance. The context c_t is the last W values of x. For jointly Gaussian variables the density
 * ratio p(x_{t+k} | c_t) / p(x_{t+k}) that the optimal InfoNCE critic learns depends on c_t only through the linear
 * prediction w_k^T c_t, so that projection is the code CPC needs at horizon k. The figure reports, for every horizon:
 *
 * - the mutual information I(c_t; x_{t+k}) = -0.5 log(1 - R^2), with R^2 the squared multiple correlation;
 * - the split of the explained variance between the slow and fast parts of the target: the share of
 *   cov(w^T c_t, x_{t+k}) that is cov(w^T c_t, s_{t+k}), which says which component the code predicts;
 * - the split of the code's variance w^T Gamma w between the slow, fast and noise parts of the context;
 * - the weights w_k over the lags of the context.
 *
 * Autocovariances come from the engine's armaAutocovariance and the normal equations from its solve.
 */
import { solve } from 'omai-engine/numerics/linalg'
import { toFlat } from 'omai-engine/tensor'
import { armaAutocovariance } from 'omai-engine/timeseries'

export interface HorizonInput {
  /** AR(1) coefficients of the slow and fast components. */
  readonly slow: number
  readonly fast: number
  /** Variance of the fast component; the slow one has variance 1. */
  readonly fastVariance: number
  /** Variance of the white noise. */
  readonly noiseVariance: number
  /** Context length W. */
  readonly window: number
  /** Largest horizon. */
  readonly maxHorizon: number
}

export interface HorizonResult {
  readonly horizons: number[]
  /** I(c_t; x_{t+k}) in nats. */
  readonly information: number[]
  /** Shares of the code's variance from the slow, fast and noise parts. */
  readonly slowShare: number[]
  readonly fastShare: number[]
  readonly noiseShare: number[]
  /** Share of the explained covariance that comes from predicting the slow component s_{t+k}. */
  readonly predictsSlow: number[]
  /** Correlation of the code with the current slow value s_t. */
  readonly slowCorrelation: number[]
  /** Weights over lags 0..W-1 (lag 0 is x_t), per horizon. */
  readonly weights: number[][]
}

/** Autocovariance of a unit-variance AR(1) component up to a lag. */
function unitAr1(phi: number, lags: number): number[] {
  const g = Array.from(armaAutocovariance([phi], [], 1, lags))
  const g0 = g[0] ?? 1
  return g.map((v) => v / g0)
}

export function horizonStudy(input: HorizonInput): HorizonResult {
  const w = input.window
  const lags = w + input.maxHorizon
  const gs = unitAr1(input.slow, lags)
  const gf = unitAr1(input.fast, lags).map((v) => v * input.fastVariance)
  const ge = (h: number) => (h === 0 ? input.noiseVariance : 0)
  const gx = (h: number) => (gs[Math.abs(h)] ?? 0) + (gf[Math.abs(h)] ?? 0) + ge(Math.abs(h))
  const part = (g: (h: number) => number) =>
    Array.from({ length: w }, (_, i) => Array.from({ length: w }, (_, j) => g(i - j)))
  const cxx = part(gx)
  const css = part((h) => gs[Math.abs(h)] ?? 0)
  const cff = part((h) => gf[Math.abs(h)] ?? 0)
  const quad = (m: number[][], v: number[]) =>
    m.reduce((s, row, i) => s + (v[i] ?? 0) * row.reduce((t, x, j) => t + x * (v[j] ?? 0), 0), 0)
  const result: HorizonResult = {
    horizons: [],
    information: [],
    slowShare: [],
    fastShare: [],
    noiseShare: [],
    slowCorrelation: [],
    predictsSlow: [],
    weights: [],
  }
  for (let k = 1; k <= input.maxHorizon; k++) {
    // Covariance of x_{t+k} with the context (x_t, x_{t-1}, ..., x_{t-W+1}).
    const cxy = Array.from({ length: w }, (_, j) => gx(k + j))
    const wk = toFlat(solve(cxx, cxy))
    const explained = wk.reduce((s, v, j) => s + v * (cxy[j] ?? 0), 0)
    const r2 = Math.min(0.999999, Math.max(0, explained / gx(0)))
    const total = quad(cxx, wk)
    const slow = quad(css, wk)
    const fast = quad(cff, wk)
    const noise = input.noiseVariance * wk.reduce((s, v) => s + v * v, 0)
    const covSlow = wk.reduce((s, v, j) => s + v * (gs[j] ?? 0), 0)
    const towardSlow = wk.reduce((s, v, j) => s + v * (gs[k + j] ?? 0), 0)
    result.horizons.push(k)
    result.information.push(-0.5 * Math.log(1 - r2))
    result.slowShare.push(total > 0 ? slow / total : 0)
    result.fastShare.push(total > 0 ? fast / total : 0)
    result.noiseShare.push(total > 0 ? noise / total : 0)
    result.slowCorrelation.push(total > 0 ? covSlow / Math.sqrt(total) : 0)
    result.predictsSlow.push(explained > 0 ? towardSlow / explained : 0)
    result.weights.push(wk)
  }
  return result
}
