/**
 * Posterior means for the normal-means problem y ~ N(θ, 1) under four sparse and non-sparse priors on θ, for the
 * sparse-Bayesian-priors figure. Each maps an array of observations to posterior means. The Gaussian and
 * spike-and-slab means are closed forms; the Laplace mean is the closed form in normal CDFs (omai's `logNdtr`, in
 * log space so it holds far into the tails); the horseshoe mean is E[1 − κ | y] y with κ = 1/(1 + λ²τ²), integrated
 * over log λ with omai's `trapezoid`. Stands in for a missing engine `shrinkageProfiles` (OMAI_ENGINE_GAPS.md,
 * linear-1).
 */
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { logNdtr, normalLogPdf } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { jamesStein } from 'omai-engine/stats'
import { item, toFlat } from 'omai-engine/tensor'

const logAddExp = (a: number, b: number) => {
  const m = Math.max(a, b)
  return m === -Infinity ? -Infinity : m + Math.log(Math.exp(a - m) + Math.exp(b - m))
}

/** Gaussian prior θ ~ N(0, τ²): the linear shrinkage τ²/(1 + τ²) · y. */
export function gaussianMean(y: readonly number[], tau: number): number[] {
  const f = (tau * tau) / (1 + tau * tau)
  return y.map((v) => f * v)
}

/**
 * Laplace prior with density e^{−|θ|/b} / (2b). With a = 1/b, the posterior is a two-piece truncated normal: on θ > 0
 * a N(y − a, 1) of weight e^{−ay} Φ(y − a), on θ < 0 a N(y + a, 1) of weight e^{ay} Φ(−y − a).
 */
export function laplaceMean(y: readonly number[], b: number): number[] {
  const a = 1 / b
  const up = y.map((v) => v - a)
  const down = y.map((v) => -(v + a))
  const logPhiUp = toFlat(logNdtr(up))
  const logPhiDown = toFlat(logNdtr(down))
  const logPdfUp = toFlat(normalLogPdf(up))
  const logPdfDown = toFlat(normalLogPdf(down))
  return y.map((v, i) => {
    const logPos = -a * v + logPhiUp[i]
    const logNeg = a * v + logPhiDown[i]
    const meanPos = up[i] + Math.exp(logPdfUp[i] - logPhiUp[i])
    const meanNeg = -down[i] - Math.exp(logPdfDown[i] - logPhiDown[i])
    const pPos = Math.exp(logPos - logAddExp(logPos, logNeg))
    return pPos * meanPos + (1 - pPos) * meanNeg
  })
}

/** Grid of u = log λ for the horseshoe integral. */
const LOG_LAMBDA = Array.from({ length: 801 }, (_, k) => -16 + (32 * k) / 800)
const DU = 32 / 800

/**
 * Horseshoe prior θ | λ ~ N(0, λ²τ²) with λ ~ C⁺(0, 1). Given λ, the posterior mean is (1 − κ) y with
 * κ = 1/(1 + λ²τ²), and p(λ | y) ∝ C⁺(λ) N(y; 0, 1 + λ²τ²); the integral runs over u = log λ (Jacobian λ).
 */
export function horseshoeMean(y: readonly number[], tau: number): number[] {
  const lambda = LOG_LAMBDA.map(Math.exp)
  const variance = lambda.map((l) => 1 + l * l * tau * tau)
  // log of C⁺(λ) λ up to a constant: log λ − log(1 + λ²).
  const logPrior = lambda.map((l, k) => LOG_LAMBDA[k] - Math.log1p(l * l))
  return y.map((v) => {
    const logW = variance.map((s2, k) => logPrior[k] - 0.5 * Math.log(s2) - (v * v) / (2 * s2))
    const m = Math.max(...logW)
    const w = logW.map((l) => Math.exp(l - m))
    const keep = w.map((wk, k) => wk * (1 - 1 / variance[k]))
    return (item(trapezoid(keep, { dx: DU })) / item(trapezoid(w, { dx: DU }))) * v
  })
}

/**
 * Spike-and-slab prior θ ~ π N(0, s²) + (1 − π) δ₀. The posterior inclusion probability compares the two marginal
 * densities of y, N(0, 1 + s²) and N(0, 1); the mean is that probability times the slab's linear shrinkage.
 */
export function spikeSlab(
  y: readonly number[],
  inclusion: number,
  slab: number,
): { mean: number[]; probability: number[] } {
  const sd = Math.sqrt(1 + slab * slab)
  const logSlab = toFlat(normalLogPdf(y.map((v) => v / sd))).map((l) => l - Math.log(sd) + Math.log(inclusion))
  const logSpike = toFlat(normalLogPdf([...y])).map((l) => l + Math.log(1 - inclusion))
  const probability = logSlab.map((l, i) => Math.exp(l - logAddExp(l, logSpike[i])))
  const f = (slab * slab) / (1 + slab * slab)
  return { mean: y.map((v, i) => probability[i] * f * v), probability }
}

/** The settings of the four priors. */
export interface PriorSettings {
  /** Gaussian prior standard deviation. */
  tau: number
  /** Laplace scale b. */
  laplace: number
  /** Horseshoe global scale. */
  horseshoe: number
  /** Spike-and-slab inclusion probability and slab standard deviation. */
  inclusion: number
  slab: number
}

/** Total squared error of each estimator on one normal-means problem. */
export interface NormalMeansErrors {
  mle: number
  jamesStein: number
  gaussian: number
  laplace: number
  horseshoe: number
  spikeSlab: number
}

/**
 * A normal-means problem with `signals` means of size `size` among `total` (the rest zero), observed once each with
 * unit noise, and the total squared error of each estimator: the observations themselves, omai's positive-part
 * `jamesStein` (the Gaussian prior with its variance estimated), and the four posterior means.
 */
export function normalMeansErrors(
  settings: PriorSettings,
  size: number,
  signals = 10,
  total = 200,
  seed = 0,
): NormalMeansErrors {
  const theta = Array.from({ length: total }, (_, i) => (i < signals ? size : 0))
  const eps = toFlat(new Generator(keyFromPath(seed, 5)).normal([total]))
  const y = theta.map((t, i) => t + eps[i])
  const sse = (est: readonly number[]) => est.reduce((s, v, i) => s + (v - theta[i]) ** 2, 0)
  return {
    mle: sse(y),
    jamesStein: sse(toFlat(jamesStein(y).estimates)),
    gaussian: sse(gaussianMean(y, settings.tau)),
    laplace: sse(laplaceMean(y, settings.laplace)),
    horseshoe: sse(horseshoeMean(y, settings.horseshoe)),
    spikeSlab: sse(spikeSlab(y, settings.inclusion, settings.slab).mean),
  }
}
