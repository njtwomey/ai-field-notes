/**
 * The autoregressive two-fidelity Gaussian process of Kennedy and O'Hagan (2000), f_hi(x) = ρ f_lo(x) + δ(x), composed
 * from the engine's Gaussian-process surrogates (`tune.fitGpSurrogate` with its Matérn 5/2 kernel fitted by marginal
 * likelihood, or `tune.gpSurrogate` with the kernels given). The cheap level is a GP on the cheap evaluations; the
 * discrepancy δ is a GP on the residuals y_hi − ρ m_lo(x_hi) of the expensive ones, and the scale ρ is the
 * generalised-least-squares estimate under the discrepancy's kernel: the log marginal likelihood of the residuals is a
 * concave quadratic in ρ, so three evaluations give its maximiser. With fitted kernels the fit alternates the kernel and
 * ρ a few rounds, as Le Gratiet's recursive scheme does.
 */
import { fitGpSurrogate, gpSurrogate, type GpHyperparameters, type GpSurrogate } from 'omai-engine/tune'

type Rows = readonly (readonly number[])[]

/** A fitted two-fidelity model: the scale, and the posterior of either fidelity at points. */
export interface TwoFidelityGp {
  readonly rho: number
  /** Posterior mean and sd of the cheap (0) or the full (1) fidelity. */
  readonly predict: (points: Rows, fidelity: 0 | 1) => { mean: number[]; std: number[] }
  /** The posterior covariance of the two fidelities at each point, ρ var_lo(x). */
  readonly crossCovariance: (points: Rows) => number[]
}

const meanOf = (v: readonly number[]) => v.reduce((a, b) => a + b, 0) / v.length
const sdOf = (v: readonly number[]) => {
  const m = meanOf(v)
  return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length) || 1
}

/**
 * The generalised-least-squares scale ρ: the maximiser of the log marginal likelihood of y − ρm under a fixed GP on
 * x (centred first when `centred`), from the quadratic through ρ = −1, 0, 1.
 */
function glsScale(x: Rows, y: readonly number[], m: readonly number[], hyper: GpHyperparameters, centred: boolean) {
  const lml = (rho: number) => {
    const r = y.map((v, i) => v - rho * m[i])
    const mu = centred ? meanOf(r) : 0
    return gpSurrogate(
      x,
      r.map((v) => v - mu),
      hyper,
    ).logMarginalLikelihood
  }
  const [fm, f0, fp] = [lml(-1), lml(0), lml(1)]
  const a = (fp + fm) / 2 - f0
  const b = (fp - fm) / 2
  return a < 0 ? -b / (2 * a) : 0
}

/** A surrogate fitted to standardised observations, with its hyperparameters in the units of the observations. */
const rawHyper = (fit: GpSurrogate, y: readonly number[]): GpHyperparameters => {
  const s2 = sdOf(y) ** 2
  return { lengthScales: fit.hyper.lengthScales, kernelScale: fit.hyper.kernelScale * s2, noise: fit.hyper.noise * s2 }
}

/**
 * Fit the two-fidelity model to cheap evaluations (xLow, yLow) and expensive ones (xHigh, yHigh). With `kernels` the
 * two kernels are held fixed (in the units of the observations, zero prior mean); otherwise both are fitted by
 * marginal likelihood (`fitGpSurrogate`, noise variance `noise`).
 */
export function twoFidelityGp(
  low: { readonly x: Rows; readonly y: readonly number[] },
  high: { readonly x: Rows; readonly y: readonly number[] },
  options: {
    readonly kernels?: readonly [GpHyperparameters, GpHyperparameters]
    readonly noise?: number
    readonly rounds?: number
  } = {},
): TwoFidelityGp {
  const noise = options.noise ?? 1e-6
  const fixed = options.kernels
  const cheap = fixed ? gpSurrogate(low.x, [...low.y], fixed[0]) : fitGpSurrogate(low.x, [...low.y], { noise })
  const m = cheap.predict(high.x).mean
  const residual = (rho: number) => high.y.map((v, i) => v - rho * m[i])
  let rho: number
  let delta: GpSurrogate
  if (fixed) {
    rho = glsScale(high.x, high.y, m, fixed[1], false)
    delta = gpSurrogate(high.x, residual(rho), fixed[1])
  } else {
    const mm = m.reduce((a, v) => a + v * v, 0)
    rho = mm > 0 ? m.reduce((a, v, i) => a + v * high.y[i], 0) / mm : 0
    delta = fitGpSurrogate(high.x, residual(rho), { noise })
    for (let round = 0; round < (options.rounds ?? 3); round++) {
      const next = glsScale(high.x, high.y, m, rawHyper(delta, residual(rho)), true)
      const settled = Math.abs(next - rho) <= 1e-8 * (1 + Math.abs(rho))
      rho = next
      delta = fitGpSurrogate(high.x, residual(rho), { noise })
      if (settled) break
    }
  }
  return {
    rho,
    predict: (points, fidelity) => {
      const p0 = cheap.predict(points)
      if (fidelity === 0) return { mean: p0.mean, std: p0.std }
      const pd = delta.predict(points)
      return {
        mean: p0.mean.map((v, i) => rho * v + pd.mean[i]),
        std: p0.std.map((s, i) => Math.sqrt(rho * rho * s * s + pd.std[i] ** 2)),
      }
    },
    crossCovariance: (points) => cheap.predict(points).std.map((s) => rho * s * s),
  }
}
