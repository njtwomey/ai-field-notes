/**
 * A two-variable latent causal system for the causal-representation-learning figure. The latents follow a
 * linear-Gaussian structural causal model z₁ → z₂ (omai-engine `linearGaussianBayesNet`, sampled with
 * `linearGaussianSample`) in three environments: no intervention, a perfect stochastic intervention on z₂ and one on
 * z₁. An invertible nonlinear map x = g(z) mixes them into observations. Candidate encoders rotate the code,
 * ẑ = R(θ) z after the mixing has been undone, which leaves the observational likelihood unchanged. The study measures
 * how each intervention's shift, the KL divergence from the observational distribution (omai-engine `klDivergence`),
 * divides between the two causal mechanisms of the code.
 */
import { klDivergence, multivariateNormal, normal } from 'omai-engine/dists'
import { linearGaussianBayesNet, linearGaussianSample, type LinearGaussianBayesNet } from 'omai-engine/pgm'
import { keyFromPath } from 'omai-engine/random'
import { cov, mean } from 'omai-engine/stats'
import { item, toArray, toFlat } from 'omai-engine/tensor'

/** Weight of z₁ in the mechanism of z₂. */
export const WEIGHT = 0.8
/** Noise variance of z₂, chosen so that z₂ has unit variance without intervention. */
export const NOISE = 1 - WEIGHT * WEIGHT
/** Mean and variance an intervention gives its target. */
export const INTERVENED = { mean: 1, variance: 1 } as const

export type Environment = 'observational' | 'doZ2' | 'doZ1'
export const ENVIRONMENTS: readonly Environment[] = ['observational', 'doZ2', 'doZ1']

/** The latent model of one environment: the intervened variable loses its parent and gets the fixed distribution. */
export function latentModel(env: Environment): LinearGaussianBayesNet {
  const z1 =
    env === 'doZ1'
      ? { name: 'z1', parents: [], weights: [], intercept: INTERVENED.mean, variance: INTERVENED.variance }
      : { name: 'z1', parents: [], weights: [], intercept: 0, variance: 1 }
  const z2 =
    env === 'doZ2'
      ? { name: 'z2', parents: [], weights: [], intercept: INTERVENED.mean, variance: INTERVENED.variance }
      : { name: 'z2', parents: ['z1'], weights: [WEIGHT], intercept: 0, variance: NOISE }
  return linearGaussianBayesNet([z1, z2])
}

export interface Cloud {
  readonly x: number[]
  readonly y: number[]
}

/** n draws of the latents in one environment. */
export function drawLatents(env: Environment, n: number, seed: number): Cloud {
  const rows = linearGaussianSample(latentModel(env), keyFromPath(seed, 73, ENVIRONMENTS.indexOf(env)), n)
  return { x: rows.map((r) => r['z1'] ?? 0), y: rows.map((r) => r['z2'] ?? 0) }
}

/**
 * The mixing x = g(z): two additive coupling steps, each invertible, so g is a bijection of the plane. The first bends
 * the z₁ direction by z₂², the second shifts x₂ by a wave in x₁.
 */
export function mix(z1: number, z2: number): [number, number] {
  const a = z1 + 0.25 * z2 * z2
  return [a, z2 + 0.7 * Math.sin(0.9 * a)]
}

/** The inverse of {@link mix}. */
export function unmix(x1: number, x2: number): [number, number] {
  const z2 = x2 - 0.7 * Math.sin(0.9 * x1)
  return [x1 - 0.25 * z2 * z2, z2]
}

export function mixCloud(c: Cloud): Cloud {
  const pts = c.x.map((v, i) => mix(v, c.y[i]))
  return { x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) }
}

/** The code of an encoder that undoes the mixing and rotates: ẑ₁ = cos θ z₁ + sin θ z₂, ẑ₂ = −sin θ z₁ + cos θ z₂. */
export function encode(c: Cloud, angle: number): Cloud {
  const co = Math.cos(angle)
  const si = Math.sin(angle)
  return { x: c.x.map((v, i) => co * v + si * c.y[i]), y: c.x.map((v, i) => -si * v + co * c.y[i]) }
}

/** Sample mean and covariance (divided by n) of a two-dimensional cloud. */
export interface Moments {
  readonly mean: [number, number]
  readonly covariance: [[number, number], [number, number]]
}

export function moments(c: Cloud): Moments {
  const s = toArray(cov([c.x, c.y], undefined, { ddof: 0 })) as number[][]
  return {
    mean: [mean(c.x), mean(c.y)],
    covariance: [
      [s[0][0], s[0][1]],
      [s[1][0], s[1][1]],
    ],
  }
}

/** The moments of the code R(θ) z when z has moments m. */
export function rotateMoments(m: Moments, angle: number): Moments {
  const c = Math.cos(angle)
  const s = Math.sin(angle)
  const [[a, b], [, d]] = m.covariance
  const v1 = c * c * a + 2 * c * s * b + s * s * d
  const v2 = s * s * a - 2 * c * s * b + c * c * d
  const k = -c * s * a + (c * c - s * s) * b + c * s * d
  return {
    mean: [c * m.mean[0] + s * m.mean[1], -s * m.mean[0] + c * m.mean[1]],
    covariance: [
      [v1, k],
      [k, v2],
    ],
  }
}

/** KL(p_e ‖ p_0) between the Gaussians fitted to an environment and to the observational data. */
export function totalShift(env: Moments, base: Moments): number {
  return item(
    klDivergence(
      multivariateNormal(env.mean, { covariance: env.covariance }),
      multivariateNormal(base.mean, { covariance: base.covariance }),
    ),
  )
}

/** How one environment's shift divides between the root mechanism and the child mechanism of a causal order. */
export interface Split {
  /** KL divergence between the root's marginals. */
  readonly root: number
  /** Expected KL divergence between the child's conditionals: the total minus the root's share (chain rule). */
  readonly child: number
}

/**
 * The split of an environment's shift in the code at angle θ, for both causal orders: order 0 is ẑ₁ → ẑ₂, order 1 is
 * ẑ₂ → ẑ₁. The total is the same for every θ, because the KL divergence is unchanged by an invertible map applied to
 * both distributions.
 */
export function splitShift(env: Moments, base: Moments, angle: number, total: number): [Split, Split] {
  const e = rotateMoments(env, angle)
  const b = rotateMoments(base, angle)
  const rootShift = (i: 0 | 1) =>
    item(
      klDivergence(normal(e.mean[i], Math.sqrt(e.covariance[i][i])), normal(b.mean[i], Math.sqrt(b.covariance[i][i]))),
    )
  const r0 = rootShift(0)
  const r1 = rootShift(1)
  return [
    { root: r0, child: Math.max(0, total - r0) },
    { root: r1, child: Math.max(0, total - r1) },
  ]
}

/**
 * The mechanism-shift score of a code: for the better causal order, the sum over environments of the shift outside
 * the single most-changed mechanism (with two variables, the smaller share). It is 0 when every intervention changes
 * one mechanism of the code.
 */
export function shiftScore(splits: readonly [Split, Split][]): { score: number; order: 0 | 1 } {
  const perOrder = [0, 1].map((o) => splits.reduce((sum, s) => sum + Math.min(s[o].root, s[o].child), 0))
  return perOrder[0] <= perOrder[1] ? { score: perOrder[0], order: 0 } : { score: perOrder[1], order: 1 }
}

/** Mean log-likelihood per point of the observational code under the Gaussian fitted to it. */
export function observationalLogLikelihood(obs: Cloud, angle: number): number {
  const code = encode(obs, angle)
  const m = moments(code)
  const rows = code.x.map((v, i) => [v, code.y[i]])
  return mean(toFlat(multivariateNormal(m.mean, { covariance: m.covariance }).logProb(rows)))
}

export interface CausalStudy {
  readonly latents: Record<Environment, Cloud>
  readonly observations: Record<Environment, Cloud>
  readonly fits: Record<Environment, Moments>
  /** Total shift of each intervention, the same in every code. */
  readonly totals: Record<'doZ2' | 'doZ1', number>
  readonly angles: number[]
  /** Mechanism-shift score at each angle, with the interventions chosen. */
  readonly score: number[]
  /** Observational log-likelihood at each angle minus its value at θ = 0 (nats per point). */
  readonly likelihoodGap: number[]
}

/** Draw every environment, fit the moments, and scan the angle grid (degrees). */
export function causalStudy(
  n: number,
  seed: number,
  interventions: readonly ('doZ2' | 'doZ1')[],
  degrees: readonly number[],
): CausalStudy {
  const latents = Object.fromEntries(ENVIRONMENTS.map((e) => [e, drawLatents(e, n, seed)])) as Record<
    Environment,
    Cloud
  >
  const observations = Object.fromEntries(ENVIRONMENTS.map((e) => [e, mixCloud(latents[e])])) as Record<
    Environment,
    Cloud
  >
  const fits = Object.fromEntries(ENVIRONMENTS.map((e) => [e, moments(latents[e])])) as Record<Environment, Moments>
  const totals = {
    doZ2: totalShift(fits.doZ2, fits.observational),
    doZ1: totalShift(fits.doZ1, fits.observational),
  }
  const angles = degrees.map((d) => (d * Math.PI) / 180)
  const score = angles.map(
    (a) => shiftScore(interventions.map((e) => splitShift(fits[e], fits.observational, a, totals[e]))).score,
  )
  const base = observationalLogLikelihood(latents.observational, 0)
  const likelihoodGap = angles.map((a) => base - observationalLogLikelihood(latents.observational, a))
  return { latents, observations, fits, totals, angles: [...degrees], score, likelihoodGap }
}
