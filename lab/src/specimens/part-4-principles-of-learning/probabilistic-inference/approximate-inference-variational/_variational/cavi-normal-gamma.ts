/**
 * Coordinate ascent variational inference for xᵢ ~ N(μ, τ⁻¹) with the conjugate prior μ | τ ~ N(μ₀, (λ₀τ)⁻¹),
 * τ ~ Gamma(a₀, b₀) (shape, rate), following Bishop (2006, §10.1.3), with the exact Normal-Gamma posterior and log
 * evidence for comparison. Adapted from the site's CAVI note (coordinate-ascent-variational-inference-for-a-gaussian).
 */
import { digamma, lgamma } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'

export type Prior = { mu0: number; lambda0: number; a0: number; b0: number }
/** q(μ) = N(mu, 1/lambda) and q(τ) = Gamma(a, b). */
export type Factors = { mu: number; lambda: number; a: number; b: number }
/** Normal-Gamma: μ | τ ~ N(mu, (lambda τ)⁻¹), τ ~ Gamma(a, b). */
export type NormalGamma = { mu: number; lambda: number; a: number; b: number }

const LOG_2PI = Math.log(2 * Math.PI)
const psi = (x: number) => item(digamma(x))
const lg = (x: number) => item(lgamma(x))

export type Stats = { n: number; mean: number; sumSq: (c: number) => number }

export function statistics(x: number[]): Stats {
  const n = x.length
  const mean = x.reduce((s, v) => s + v, 0) / n
  return { n, mean, sumSq: (c) => x.reduce((s, v) => s + (v - c) ** 2, 0) }
}

/** q(μ) update: precision (λ₀ + N) E[τ], mean (λ₀μ₀ + N x̄)/(λ₀ + N). */
export function updateMu(q: Factors, s: Stats, p: Prior): Factors {
  const mu = (p.lambda0 * p.mu0 + s.n * s.mean) / (p.lambda0 + s.n)
  return { ...q, mu, lambda: (p.lambda0 + s.n) * (q.a / q.b) }
}

/** q(τ) update: shape a₀ + (N + 1)/2, rate b₀ + ½ E_μ[Σ(xᵢ − μ)² + λ₀(μ − μ₀)²]. */
export function updateTau(q: Factors, s: Stats, p: Prior): Factors {
  const expected = s.sumSq(q.mu) + s.n / q.lambda + p.lambda0 * ((q.mu - p.mu0) ** 2 + 1 / q.lambda)
  return { ...q, a: p.a0 + (s.n + 1) / 2, b: p.b0 + 0.5 * expected }
}

/** ELBO = E_q[log p(x, μ, τ)] + H[q(μ)] + H[q(τ)], in closed form. */
export function elbo(q: Factors, s: Stats, p: Prior): number {
  const eTau = q.a / q.b
  const eLogTau = psi(q.a) - Math.log(q.b)
  const likelihood = (s.n / 2) * (eLogTau - LOG_2PI) - (eTau / 2) * (s.sumSq(q.mu) + s.n / q.lambda)
  const priorMu =
    0.5 * (Math.log(p.lambda0) + eLogTau - LOG_2PI) - (p.lambda0 * eTau * ((q.mu - p.mu0) ** 2 + 1 / q.lambda)) / 2
  const priorTau = p.a0 * Math.log(p.b0) - lg(p.a0) + (p.a0 - 1) * eLogTau - p.b0 * eTau
  const entropyMu = 0.5 * (LOG_2PI + 1 - Math.log(q.lambda))
  const entropyTau = q.a - Math.log(q.b) + lg(q.a) + (1 - q.a) * psi(q.a)
  return likelihood + priorMu + priorTau + entropyMu + entropyTau
}

/** One CAVI state: E[μ] and E[τ] after the q(μ) update (the half step) and after the q(τ) update, and the ELBO. */
export type CaviStep = { half: [number, number]; at: [number, number]; q: Factors; elbo: number }

/**
 * CAVI from q(μ) = N(μ₀, ((λ₀ + N) τ₀)⁻¹) and q(τ) with mean τ₀, for up to `iterations` sweeps, stopping when the
 * ELBO changes by less than 1e-10.
 */
export function caviRun(x: number[], p: Prior, tau0: number, iterations = 30): CaviStep[] {
  const s = statistics(x)
  const aN = p.a0 + (s.n + 1) / 2
  let q: Factors = { mu: p.mu0, lambda: (p.lambda0 + s.n) * tau0, a: aN, b: aN / tau0 }
  const steps: CaviStep[] = [{ half: [q.mu, tau0], at: [q.mu, tau0], q, elbo: elbo(q, s, p) }]
  for (let t = 0; t < iterations; t++) {
    const half = updateMu(q, s, p)
    q = updateTau(half, s, p)
    const value = elbo(q, s, p)
    const change = value - steps[steps.length - 1].elbo
    steps.push({ half: [half.mu, half.a / half.b], at: [q.mu, q.a / q.b], q, elbo: value })
    if (Math.abs(change) < 1e-10) break
  }
  return steps
}

export function exactPosterior(s: Stats, p: Prior): NormalGamma {
  const lambda = p.lambda0 + s.n
  return {
    mu: (p.lambda0 * p.mu0 + s.n * s.mean) / lambda,
    lambda,
    a: p.a0 + s.n / 2,
    b: p.b0 + 0.5 * s.sumSq(s.mean) + (p.lambda0 * s.n * (s.mean - p.mu0) ** 2) / (2 * lambda),
  }
}

/** log p(x), the log evidence, from the normalising constants of prior and posterior. */
export function logEvidence(s: Stats, p: Prior): number {
  const post = exactPosterior(s, p)
  return (
    lg(post.a) -
    lg(p.a0) +
    p.a0 * Math.log(p.b0) -
    post.a * Math.log(post.b) +
    0.5 * Math.log(p.lambda0 / post.lambda) -
    (s.n / 2) * LOG_2PI
  )
}
