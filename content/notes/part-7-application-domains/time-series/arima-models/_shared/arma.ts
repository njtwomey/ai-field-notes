import { polyroots } from 'omai-engine/numerics/polynomial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { lfilter } from 'omai-engine/signal'
import { item, toFlat } from 'omai-engine/tensor'
import { acf, armaAcf, armaPacf, pacf } from 'omai-engine/timeseries'
/**
 * ARMA helpers for the figures in time-series/arima-models. Conventions follow the notes:
 * x_t = φ₁x_{t−1} + … + φ_p x_{t−p} + ε_t + θ₁ε_{t−1} + … + θ_q ε_{t−q}, with ε_t ~ N(0, 1).
 */

const CLIP = 1e6

/**
 * Simulate n values of an ARMA process, discarding a burn-in so the start-up transient is gone. The recursion is the
 * filter (1 + θ₁B + … + θ_qB^q) / (1 − φ₁B − … − φ_pB^p) applied to Gaussian noise. A non-stationary choice explodes;
 * values are clipped to ±10⁶ so the chart stays drawable and the readout says why.
 */
export function simulateArma(phi: number[], theta: number[], n: number, seed: number, burn = 200): number[] {
  const g = new Generator(keyFromPath(0, seed))
  const e = Array.from({ length: n + burn }, () => item(g.normal([])))
  const x = toFlat(lfilter([1, ...theta], [1, ...phi.map((p) => -p)], e)).slice(burn)
  let last = 0
  return x.map((v) => {
    last = Number.isNaN(v) ? last : Math.max(-CLIP, Math.min(CLIP, v))
    return last
  })
}

/** Sample autocorrelation r_0 … r_H with the biased (divide-by-n) autocovariance. */
export function sampleAcf(x: number[], H: number): number[] {
  // A fully clipped (constant) path has no variance: report zeros rather than NaN.
  return Array.from(acf(x, H).acf, (v) => (Number.isFinite(v) ? v : 0))
}

/** Sample partial autocorrelations φ_11 … φ_HH, by Durbin–Levinson on the biased autocovariances. */
export function samplePacf(x: number[], H: number): number[] {
  return Array.from(pacf(x, H, 'yule-walker-mle'), (v) => (Number.isFinite(v) ? v : 0)).slice(1)
}

/** Theoretical autocorrelations ρ_0 … ρ_H of a stationary ARMA process. */
export function theoreticalAcf(phi: number[], theta: number[], H: number): number[] {
  return Array.from(armaAcf(phi, theta, H))
}

/** Theoretical partial autocorrelations φ_11 … φ_HH of a stationary ARMA process. */
export function theoreticalPacf(phi: number[], theta: number[], H: number): number[] {
  return Array.from(armaPacf(phi, theta, H)).slice(1)
}

/**
 * Roots of 1 + a₁z + a₂z² (a quadratic, or linear when a₂ = 0), as [re, im] pairs. The AR polynomial is
 * 1 − φ₁z − φ₂z², so pass (−φ₁, −φ₂); the MA polynomial is 1 + θ₁z + θ₂z², so pass (θ₁, θ₂).
 */
export function quadraticRoots(a1: number, a2: number): [number, number][] {
  const coefficients = [1, a1, a2]
  while (coefficients.length > 1 && Math.abs(coefficients[coefficients.length - 1]) < 1e-12) coefficients.pop()
  if (coefficients.length < 2) return []
  const roots = polyroots(coefficients)
  const im = toFlat(roots.im)
  return toFlat(roots.re).map((re, i): [number, number] => [re, Math.abs(im[i]) < 1e-12 ? 0 : im[i]])
}

/** Smallest root modulus of 1 + a₁z + a₂z²; the process is stationary (or invertible) when it exceeds 1. */
export function minRootModulus(a1: number, a2: number): number {
  const roots = quadraticRoots(a1, a2)
  return roots.length ? Math.min(...roots.map(([re, im]) => Math.hypot(re, im))) : Infinity
}
