/**
 * Exact flows for the figures of this chapter, composed from omai-engine's `gaussianMixtureTruth` (the exact noised
 * score of an isotropic Gaussian mixture, and the exact marginal velocity of the straight path
 * x_t = (1 − t) x₀ + t x₁ from x₀ ~ N(0, I) to it) and `defineSchedule`: trajectories of that velocity by RK4
 * (`odeint`) for drawing, and the coefficients and marginal densities of stochastic interpolants
 * x_t = α_t x₀ + β_t x₁ + γ_t z. Time runs from noise (t = 0) to data (t = 1); the engine's schedules run the other
 * way, so they are called at u = 1 − t where noted.
 */
import { odeint, rk4 } from 'omai-engine/dynamics/ode'
import { defineSchedule, gaussianMixtureTruth, type GaussianMixtureTruth, linearSchedule } from 'omai-engine/stochastic'
import { tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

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
  const field = (t: number, y: Value): Value => truth.velocity(y, t)
  return toArray(
    odeint(field, tensor(start), times, { method: rk4({ dt: Math.abs(to - from) / steps }) }),
  ) as number[][][]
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
