/**
 * The computations of the diffusion figures (`figures.tsx`), composed from omai-engine calls: a three-component 2-D
 * Gaussian mixture with full covariances and its exact noised score (`grad` of a log-sum-exp of Gaussian log densities;
 * the mixture helpers in `mixture.ts` take axis-aligned components only), the discrete linear and cosine schedules
 * (`discreteSchedule` of `linearBetas` / `cosineBetas`, T = 1000), DDPM and DDIM (`ddpmSampler`, `ddimSampler`
 * stepped from a shared start) and the probability-flow ODE of `vpSde` by fixed-step RK4 (`odeint` with `rk4`), and the
 * learned noise predictor: an `mlp` on x and sinusoidal features of t, trained on `diffusionBatch` minibatches by Adam
 * with `weightedDiffusionLoss` (ε-prediction), run in the page's worker.
 */
import { grad, valueAndGrad } from 'omai-engine/autodiff'
import { odeint, rk4 } from 'omai-engine/dynamics/ode'
import { mlp, type Params } from 'omai-engine/nn'
import { inv, slogdet } from 'omai-engine/numerics/linalg'
import { adam, applyUpdates } from 'omai-engine/optim'
import { categorical, foldIn, keyFromPath, normal, permutation } from 'omai-engine/random'
import {
  cosineBetas,
  ddimSampler,
  ddpmSampler,
  diffusionBatch,
  discreteSchedule,
  linearBetas,
  probabilityFlow,
  vpSde,
  weightedDiffusionLoss,
  type DiffusionModel,
  type NoiseSchedule,
  type SamplerState,
} from 'omai-engine/stochastic'
import {
  add,
  concat,
  cos,
  item,
  logsumexp,
  matmul,
  mul,
  ravel,
  sin,
  slice,
  sub,
  sum,
  take,
  tensor,
  toArray,
  toFlat,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'
import { nullTracer, startRun, stepContext } from 'omai-engine/trace'

/** The mixture: two elongated blobs (one tilted) and a small round one; covariances in full. */
export const MIX = {
  weights: [0.4, 0.35, 0.25],
  means: [
    [-1.5, -0.5],
    [1.2, 1.2],
    [1.5, -1.3],
  ],
  covariances: [
    [
      [0.35, 0.2],
      [0.2, 0.2],
    ],
    [
      [0.25, 0],
      [0, 0.45],
    ],
    [
      [0.2, 0],
      [0, 0.2],
    ],
  ],
} as const

/** 600 draws from the mixture (a component by its weight, then mean + L z with L the Cholesky factor), row-major. */
export function mixtureSamples(n: number, path: string): number[][] {
  const root = keyFromPath(0, path)
  const k = toFlat(categorical(foldIn(root, 0), [...MIX.weights], [n]))
  const z = toArray(normal(foldIn(root, 1), [n, 2])) as number[][]
  // The Cholesky factor of each covariance, closed form for 2 × 2.
  const L = MIX.covariances.map((c) => {
    const a = Math.sqrt(c[0][0])
    const b = c[1][0] / a
    return [a, b, Math.sqrt(c[1][1] - b * b)] as const
  })
  return z.map((r, i) => {
    const c = k[i] ?? 0
    const [a, b, d] = L[c] ?? [1, 0, 1]
    const m = MIX.means[c] ?? [0, 0]
    return [m[0] + a * (r[0] ?? 0), m[1] + b * (r[0] ?? 0) + d * (r[1] ?? 0)]
  })
}

/**
 * log p_t(x) per row for x_t = α x₀ + σ ε: component k becomes N(α μ_k, α² Σ_k + σ² I), so log p_t is a log-sum-exp of
 * Gaussian log densities (each precision and log determinant from `inv` and `slogdet`).
 */
export function logDensity(x: Value, alpha: number, sigma: number): Value {
  const total = MIX.weights.reduce((a, b) => a + b, 0)
  const parts = MIX.means.map((m, k) => {
    const S = MIX.covariances[k] ?? MIX.covariances[0]
    const C = S.map((row, i) => row.map((v, j) => alpha * alpha * v + (i === j ? sigma * sigma : 0)))
    const P = inv(C)
    const d = sub(x, [alpha * m[0], alpha * m[1]])
    const quad = sum(mul(matmul(d, P), d), 1, true)
    const logNorm = Math.log((MIX.weights[k] ?? 0) / total) - Math.log(2 * Math.PI) - 0.5 * item(slogdet(C).logabsdet)
    return add(mul(quad, -0.5), logNorm)
  })
  return logsumexp(concat(parts, 1), 1)
}

/** The exact score ∇ₓ log p_t(x) per row. */
export const score = (x: Value, alpha: number, sigma: number): Value =>
  grad((y: Value) => sum(logDensity(y, alpha, sigma)))(x) as Value

/** The exact noise predictor ε̂(x, t) = −σ(t) ∇ log p_t(x) on a schedule, for the engine's samplers. */
export const exactModel =
  (schedule: NoiseSchedule): DiffusionModel =>
  (x, t) =>
    mul(score(x, schedule.alpha(t), schedule.sigma(t)), -schedule.sigma(t))

/** The two discrete schedules of the forward figure (T = 1000; step k at t = k / T). */
export const SCHEDULES = {
  linear: discreteSchedule(linearBetas(1000)),
  cosine: discreteSchedule(cosineBetas(1000)),
}
export type ScheduleId = keyof typeof SCHEDULES

/** One sampler's kept states: about `frames` + 1 clouds [N][2], and the model calls so far at each. */
export interface SamplerFrames {
  readonly clouds: number[][][]
  readonly evaluations: number[]
}

/** The kept indices of a run of `steps` steps: about `frames` + 1 of them, first and last included. */
const keptSteps = (steps: number, frames: number) => {
  const every = Math.max(1, Math.ceil(steps / frames))
  const out: number[] = []
  for (let i = 0; i <= steps; i += every) out.push(i)
  if (out.at(-1) !== steps) out.push(steps)
  return out
}

/** DDPM (ancestral) or DDIM (η = 0) with the exact model, from a shared start, keeping about `frames` states. */
export function discreteSampler(
  schedule: NoiseSchedule,
  method: 'ddpm' | 'ddim',
  start: Tensor,
  steps: number,
  frames: number,
  path: string,
): SamplerFrames {
  const options = { schedule, model: exactModel(schedule), shape: start.shape, steps }
  const algorithm = method === 'ddpm' ? ddpmSampler(options) : ddimSampler(options)
  const run = startRun(nullTracer, { name: `diffusion-${method}`, seed: 0, config: {} })
  const root = keyFromPath(0, path)
  const kept = new Set(keptSteps(steps, frames))
  let state: SamplerState = { x: start, x0Hat: start, step: 0, t: schedule.tMax }
  const clouds = [toArray(state.x) as number[][]]
  const evaluations = [0]
  for (let i = 0; i < steps; i++) {
    state = algorithm.step(state, stepContext(i, foldIn(root, i), run))
    if (kept.has(i + 1)) {
      clouds.push(toArray(state.x) as number[][])
      evaluations.push(i + 1)
    }
  }
  return { clouds, evaluations }
}

/** The probability-flow ODE of the VP SDE (β from 0.1 to 20) from t = 1 down by `steps` RK4 steps (4 calls each). */
export function flowSampler(start: Tensor, steps: number): SamplerFrames {
  const sde = vpSde()
  const s = sde.schedule
  const flow = probabilityFlow(sde, (t, y) => score(y, s.alpha(t), s.sigma(t)))
  const dt = (s.tMax - s.tMin) / steps
  const times = Array.from({ length: steps + 1 }, (_, i) => (i === steps ? s.tMin : s.tMax - i * dt))
  const n = start.shape[0] ?? 0
  const path = odeint((t, y) => flow(t, y), start, times, { method: rk4({ dt }) })
  return {
    clouds: times.map((_, i) => (toArray(slice(path, [i, 0, 0], [i + 1, n, 2])) as number[][][])[0] ?? []),
    evaluations: times.map((_, i) => 4 * i),
  }
}

// ── The learned noise predictor ──────────────────────────────────────────────────────────────────────────────────────

/** The small schedule of the learned denoiser: T = 100 linear betas up to 0.2. */
export const SMALL = discreteSchedule(linearBetas(100, { end: 0.2 }))
const FREQUENCIES = 4

/** Features of the time: t and sin, cos of 2ᵏ π t for k < 4 (9 columns). */
function timeFeatures(times: readonly number[]): Value {
  const t = tensor(times.map((v) => [v]))
  const parts: Value[] = [t]
  for (let k = 0; k < FREQUENCIES; k++) {
    const a = mul(t, Math.PI * 2 ** k)
    parts.push(sin(a), cos(a))
  }
  return concat(parts, 1)
}

/** The network 11 → 32 → 32 → 2 (ReLU) on [x, features(t)], from the seed. */
export const denoiserNet = (seed: number) =>
  mlp([2 + 1 + 2 * FREQUENCIES, 32, 32, 2], { key: keyFromPath(seed, 'lab-diffusion-denoiser') })

/** The trained network as the samplers' model. */
export function networkModel(net: ReturnType<typeof denoiserNet>, params: Params): DiffusionModel {
  return (x, t) => net.apply(params, concat([x, timeFeatures(new Array<number>(x.shape[0] ?? 0).fill(t))], 1))
}

export interface DenoiserInput {
  readonly steps: number
  readonly seed: number
}
export interface DenoiserRun {
  readonly input: DenoiserInput
  readonly step: number[]
  readonly loss: number[]
  readonly params: number[]
}

/** Train the noise predictor on the 600 mixture points: Adam at 0.01 falling linearly to a tenth, minibatches of 128. */
export function* denoiserRun(input: DenoiserInput): Generator<number, DenoiserRun> {
  const data = tensor(mixtureSamples(600, 'lab-diffusion-data'))
  const n = data.shape[0] ?? 0
  const net = denoiserNet(input.seed)
  let params = net.params
  const root = keyFromPath(input.seed, 'lab-diffusion-denoiser-run')
  const steps = input.steps
  const optimiser = adam({ learningRate: (t: number) => 0.01 * Math.max(0.1, 1 - t / steps) })
  let state = optimiser.init(params)
  const B = 128
  const perEpoch = Math.floor(n / B)
  let order: number[] = []
  const step: number[] = []
  const lossCurve: number[] = []
  for (let k = 0; k < steps; k++) {
    const j = k % perEpoch
    if (j === 0) order = toFlat(permutation(foldIn(foldIn(root, 0), k / perEpoch), n))
    const batch = diffusionBatch(SMALL, take(data, order.slice(j * B, (j + 1) * B)), foldIn(foldIn(root, 1), k))
    const lossOf = (q: Params) =>
      weightedDiffusionLoss(
        net.apply(q, concat([batch.xt, timeFeatures(batch.times)], 1)),
        batch.x0,
        batch.noise,
        batch.times,
        SMALL,
        { prediction: 'epsilon', weighting: 'simple' },
      )
    const { value, grad: g } = valueAndGrad(lossOf)(params)
    const { updates, state: next } = optimiser.update(g, state, params)
    params = applyUpdates(params, updates) as Params
    state = next
    if (k % 10 === 0 || k === steps - 1) {
      step.push(k + 1)
      lossCurve.push(item(value))
    }
    if (k % 50 === 0) yield k / steps
  }
  return { input, step, loss: lossCurve, params: Array.from(ravel(params).flat) }
}
