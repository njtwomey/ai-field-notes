/**
 * Exact flows for the figures of this chapter, composed from omai-engine's `gaussianMixtureTruth` (the exact noised
 * score of an isotropic Gaussian mixture) and `defineSchedule`: the marginal velocity of the straight path
 * x_t = (1 − t) x₀ + t x₁ from x₀ ~ N(0, I) to a mixture, trajectories of that velocity by RK4 (`odeint`), and the
 * coefficients and marginal densities of stochastic interpolants x_t = α_t x₀ + β_t x₁ + γ_t z. Time runs from noise
 * (t = 0) to data (t = 1); the engine's schedules run the other way, so they are called at u = 1 − t where noted.
 */
import { odeint, rk4 } from 'omai-engine/dynamics/ode'
import {
  defineSchedule,
  gaussianMixtureTruth,
  type GaussianMixtureTruth,
  linearSchedule,
  type NoiseSchedule,
} from 'omai-engine/stochastic'
import { add, div, mul, sub, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** Three isotropic Gaussian modes in the plane (standard deviation 0.35, equal weights). */
export const MIXTURE_2D: GaussianMixtureTruth = gaussianMixtureTruth({
  means: [
    [-2, 1.2],
    [2, 1.2],
    [0, -1.8],
  ],
  stds: 0.35,
})

/** Two modes on the line: 0.4 N(−1.5, 0.25²) + 0.6 N(1.2, 0.45²). */
export const MIXTURE_1D: GaussianMixtureTruth = gaussianMixtureTruth({
  means: [[-1.5], [1.2]],
  stds: [0.25, 0.45],
  weights: [0.4, 0.6],
})

/**
 * The straight path as an engine schedule over u = 1 − t: x = α(u) x₁ + σ(u) ε with α = 1 − u and σ = u. (`kind` is
 * only a label here; the path is neither variance preserving nor exploding.)
 */
export const STRAIGHT: NoiseSchedule = defineSchedule({
  name: 'straight',
  kind: 'vp',
  tMin: 1e-3,
  tMax: 1,
  alpha: (u) => 1 - u,
  sigma: (u) => u,
  dLogAlpha: (u) => -1 / (1 - u),
  dSigma2: (u) => 2 * u,
})

/**
 * The exact marginal velocity v(x, t) = E[x₁ − x₀ | x_t = x] of the straight path to a mixture, for a batch `[B, D]`.
 * For t ≤ 1/2 it is (x̂₁ − x) / (1 − t) with the posterior mean x̂₁ of the data; for t > 1/2 it is
 * (x + (1 − t) ∇log p_t(x)) / t, using E[x₀ | x] = −(1 − t) ∇log p_t(x). Both forms are the same function; each is
 * used where it does not divide by a small number.
 */
export function exactVelocity(truth: GaussianMixtureTruth, t: number, x: Value): Value {
  if (t <= 0.5) {
    const tt = Math.max(t, 1e-4)
    const x1 = truth.model(STRAIGHT, 'x0')(x, 1 - tt)
    return div(sub(x1, x), 1 - tt)
  }
  return div(add(x, mul(truth.score(x, STRAIGHT, 1 - t), 1 - t)), t)
}

/**
 * Trajectories of the exact flow from `start` at time `from` to time `to`, by RK4 with `steps` steps.
 *
 * @returns The states at the `steps + 1` times, `[steps + 1][B][D]`.
 */
export function exactPaths(
  truth: GaussianMixtureTruth,
  start: number[][],
  from: number,
  to: number,
  steps: number,
): number[][][] {
  if (start.length === 0) return Array.from({ length: steps + 1 }, () => [])
  const times = Array.from({ length: steps + 1 }, (_, i) => from + ((to - from) * i) / steps)
  const field = (t: number, y: Value): Value => exactVelocity(truth, t, y)
  return toArray(
    odeint(field, tensor(start), times, { method: rk4({ dt: Math.abs(to - from) / steps }) }),
  ) as number[][][]
}

/**
 * The exact average velocity u(x, r, t) = (x_t − x_r) / (t − r) of the straight-path flow over [r, t], for points x at
 * time r: the displacement of the exact flow (RK4, `steps` steps) divided by the interval, so that one step
 * x + (t − r) u lands exactly on the trajectory (the quantity mean-flow and shortcut models learn).
 *
 * @returns One average velocity per point, `[B][D]`.
 */
export function averageVelocity(
  truth: GaussianMixtureTruth,
  x: number[][],
  r: number,
  t: number,
  steps = 32,
): number[][] {
  if (t === r) return toArray(exactVelocity(truth, r, tensor(x))) as number[][]
  const end = exactPaths(truth, x, r, t, steps).at(-1) ?? []
  return x.map((p, i) => p.map((v, d) => ((end[i]?.[d] ?? v) - v) / (t - r)))
}

/** The interpolant paths of the stochastic-interpolants figure. */
export type InterpolantPath = 'linear' | 'trigonometric' | 'vp'

/** The coefficients of x_t = α_t x₀ + β_t x₁ + γ_t z at one time. */
export interface InterpolantCoefficients {
  readonly alpha: number
  readonly beta: number
  readonly gamma: number
}

/** The variance-preserving diffusion with the linear β schedule (β from 0.1 to 20), called at u = 1 − t. */
const VP = linearSchedule()

/**
 * The coefficients of a path, with the latent noise γ_t = √(a t (1 − t)).
 *
 * @param path - 'linear' (α = 1 − t, β = t), 'trigonometric' (α = cos πt/2, β = sin πt/2) or 'vp' (α = σ(1 − t),
 *   β = α(1 − t) of the variance-preserving diffusion).
 * @param a - The scale of the latent noise (0 for none).
 * @param t - The time in [0, 1].
 */
export function interpolantCoefficients(path: InterpolantPath, a: number, t: number): InterpolantCoefficients {
  const gamma = Math.sqrt(Math.max(a * t * (1 - t), 0))
  if (path === 'linear') return { alpha: 1 - t, beta: t, gamma }
  if (path === 'trigonometric') return { alpha: Math.cos((Math.PI * t) / 2), beta: Math.sin((Math.PI * t) / 2), gamma }
  const u = Math.min(Math.max(1 - t, 0), 1)
  return { alpha: u === 0 ? 0 : VP.sigma(u), beta: u === 0 ? 1 : VP.alpha(u), gamma }
}

/**
 * The density of x_t on a grid of points, for x₀ ~ N(0, 1), x₁ from a 1-D mixture and z ~ N(0, 1) independent: x_t is
 * β_t x₁ plus Gaussian noise of variance α_t² + γ_t², a mixture the engine's `logDensity` evaluates once the
 * interpolant is written as a schedule with signal β_t and noise √(α_t² + γ_t²).
 *
 * @returns p_t at each grid point.
 */
export function interpolantDensity(
  truth: GaussianMixtureTruth,
  path: InterpolantPath,
  a: number,
  t: number,
  grid: readonly number[],
): number[] {
  const c = interpolantCoefficients(path, a, t)
  const schedule = defineSchedule({
    name: 'interpolant',
    kind: 'vp',
    tMin: 0,
    tMax: 1,
    alpha: () => c.beta,
    sigma: () => Math.sqrt(c.alpha * c.alpha + c.gamma * c.gamma),
    dLogAlpha: () => 0,
    dSigma2: () => 0,
  })
  return Array.from(
    toFlat(
      truth.logDensity(
        grid.map((x) => [x]),
        schedule,
        t,
      ),
    ),
    Math.exp,
  )
}
