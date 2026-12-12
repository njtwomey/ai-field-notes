/**
 * A two-dimensional Gaussian mixture with axis-aligned (anisotropic) components and its exact noised score, composed
 * from engine calls (omai's `gaussianMixtureTruth` takes isotropic components only, gap DY-6), and the three reverse
 * samplers of the showcase run from one shared start: DDPM and DDIM as omai samplers stepped by hand, and the
 * probability-flow ODE (`probabilityFlow` of `vpSde`) integrated by fixed-step RK4 (`odeint` with `rk4`). A copy of
 * the site's diffusion-models/_shared/anisotropic-mixture.ts (the lab never imports the site), with draws from the
 * mixture added.
 *
 * Under x_t = α(t) x₀ + σ(t) ε, component k becomes N(α μ_k, diag(α² s_k² + σ²)), so log p_t is a log-sum-exp of
 * Gaussian log densities and the score is its gradient (`grad`).
 */
import { grad } from 'omai-engine/autodiff'
import { odeint, rk4 } from 'omai-engine/dynamics/ode'
import { categorical, foldIn, keyFromPath, normal } from 'omai-engine/random'
import {
  ddimSampler,
  ddpmSampler,
  probabilityFlow,
  vpSde,
  type DiffusionModel,
  type NoiseSchedule,
  type SamplerState,
} from 'omai-engine/stochastic'
import {
  add,
  concat,
  div,
  logsumexp,
  mul,
  slice,
  square,
  sub,
  sum,
  tensor,
  toFlat,
  type Tensor,
  type TensorLike,
  type Value,
} from 'omai-engine/tensor'
import { nullTracer, startRun, stepContext } from 'omai-engine/trace'

/** A mixture: weights (normalised here), means and per-axis standard deviations. */
export interface AnisotropicMixture {
  readonly weights: readonly number[]
  readonly means: readonly (readonly [number, number])[]
  readonly stds: readonly (readonly [number, number])[]
}

/** The variance-preserving SDE (β from 0.1 to 20) and its schedule. */
export const SDE = vpSde()
export const SCHEDULE: NoiseSchedule = SDE.schedule

/**
 * log p_t(x) per row, for x_t = α(t) x₀ + σ(t) ε.
 *
 * @param mix - The mixture.
 * @param x - Points `[N, 2]`.
 * @param t - The time in [0, 1].
 * @returns The log densities `[N]`.
 */
export function logDensity(mix: AnisotropicMixture, x: TensorLike, t: number): Value {
  const a = SCHEDULE.alpha(t)
  const s2 = SCHEDULE.sigma(t) ** 2
  const total = mix.weights.reduce((p, q) => p + q, 0)
  const X = typeof x === 'object' && x !== null && 'shape' in x ? (x as Value) : tensor(x as number[][])
  const parts = mix.means.map((m, k) => {
    const sd = mix.stds[k] ?? [1, 1]
    const v = [a * a * sd[0] * sd[0] + s2, a * a * sd[1] * sd[1] + s2]
    const quad = sum(div(square(sub(X, [a * m[0], a * m[1]])), v), 1, true)
    const logNorm =
      Math.log((mix.weights[k] ?? 0) / total) - 0.5 * (Math.log(2 * Math.PI * v[0]) + Math.log(2 * Math.PI * v[1]))
    return add(mul(quad, -0.5), logNorm)
  })
  return logsumexp(concat(parts, 1), 1)
}

/**
 * The exact score ∇ₓ log p_t(x) per row.
 *
 * @param mix - The mixture.
 * @param x - Points `[N, 2]`.
 * @param t - The time.
 * @returns The scores `[N, 2]`.
 */
export function score(mix: AnisotropicMixture, x: Value, t: number): Value {
  return grad((y: Value) => sum(logDensity(mix, y, t)))(x) as Value
}

/** The exact noise predictor ε̂(x, t) = −σ(t) ∇ log p_t(x), for the engine's samplers. */
export const epsilonModel =
  (mix: AnisotropicMixture): DiffusionModel =>
  (x, t) =>
    mul(score(mix, x, t), -SCHEDULE.sigma(t))

/** One sampler's run: the cloud after every step (flat, row-major), the time of each, and the model calls so far. */
export interface SamplerRun {
  readonly clouds: number[][]
  readonly times: number[]
  readonly evaluations: number[]
}

/** The shared start of every sampler: σ(t_max) ε with ε ~ N(0, I) drawn once from the path. */
export function sharedStart(particles: number, path: string): Tensor {
  return mul(normal(keyFromPath(0, path), [particles, 2]), SCHEDULE.sigma(SCHEDULE.tMax)) as Tensor
}

/**
 * Run DDPM (ancestral, `steps` steps) or DDIM (η = 0) from a given start, keeping every state.
 *
 * @param mix - The mixture whose exact model drives the sampler.
 * @param method - Which sampler.
 * @param start - The shared start `[N, 2]`.
 * @param steps - The number of steps.
 * @param path - The key path of DDPM's fresh noise.
 * @returns The run.
 */
export function discreteSamplerRun(
  mix: AnisotropicMixture,
  method: 'ddpm' | 'ddim',
  start: Tensor,
  steps: number,
  path: string,
): SamplerRun {
  const options = { schedule: SCHEDULE, model: epsilonModel(mix), shape: start.shape, steps }
  const algorithm = method === 'ddpm' ? ddpmSampler(options) : ddimSampler(options)
  const run = startRun(nullTracer, { name: `samplers-${method}`, seed: 0, config: {} })
  const root = keyFromPath(0, path)
  let state: SamplerState = { x: start, x0Hat: start, step: 0, t: SCHEDULE.tMax }
  const clouds = [Array.from(toFlat(state.x))]
  const times = [state.t]
  for (let i = 0; i < steps; i++) {
    state = algorithm.step(state, stepContext(i, foldIn(root, i), run))
    clouds.push(Array.from(toFlat(state.x)))
    times.push(state.t)
  }
  return { clouds, times, evaluations: times.map((_, i) => i) }
}

/**
 * Integrate the probability-flow ODE of the VP SDE from t = 1 to the schedule's smallest time by `steps` fixed RK4
 * steps (four score evaluations each), keeping every state.
 *
 * @param mix - The mixture whose exact score drives the flow.
 * @param start - The shared start `[N, 2]`.
 * @param steps - The number of RK4 steps.
 * @returns The run.
 */
export function probabilityFlowRun(mix: AnisotropicMixture, start: Tensor, steps: number): SamplerRun {
  const flow = probabilityFlow(SDE, (t, y) => score(mix, y, t))
  // Uniform times from t_max down to t_min, one RK4 step between each pair.
  const dt = (SCHEDULE.tMax - SCHEDULE.tMin) / steps
  const times = Array.from({ length: steps + 1 }, (_, i) => (i === steps ? SCHEDULE.tMin : SCHEDULE.tMax - i * dt))
  const n = start.shape[0] ?? 0
  const path = odeint((t, y) => flow(t, y), start, times, { method: rk4({ dt }) })
  const clouds = times.map((_, i) => Array.from(toFlat(slice(path, [i, 0, 0], [i + 1, n, 2]))))
  return { clouds, times, evaluations: times.map((_, i) => 4 * i) }
}

/**
 * Draws from the mixture: a component per point by its weight, then a Gaussian draw with that component's mean and
 * per-axis standard deviations.
 *
 * @param mix - The mixture.
 * @param n - The number of points.
 * @param path - The key path of the draws.
 * @returns The points, row-major `[n, 2]`.
 */
export function sampleMixture(mix: AnisotropicMixture, n: number, path: string): number[] {
  const root = keyFromPath(0, path)
  const k = toFlat(categorical(foldIn(root, 0), [...mix.weights], [n]))
  const z = toFlat(normal(foldIn(root, 1), [n, 2]))
  return Array.from({ length: 2 * n }, (_, i) => {
    const c = k[i >> 1] ?? 0
    const axis = i % 2
    return (mix.means[c]?.[axis] ?? 0) + (mix.stds[c]?.[axis] ?? 1) * (z[i] ?? 0)
  })
}
