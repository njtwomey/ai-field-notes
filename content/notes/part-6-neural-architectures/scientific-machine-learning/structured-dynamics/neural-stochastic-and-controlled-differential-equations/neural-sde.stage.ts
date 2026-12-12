/**
 * The neural SDE figure's runs, in the site's stage worker. `trainNeuralSde` simulates Ornstein-Uhlenbeck paths
 * dX = θ(μ − X) dt + σ dW exactly (engine `ornsteinUhlenbeck`, `simulateDiffusion`), observes them every Δt, and fits a
 * drift network f and a diffusion network g (softplus output) by Adam on the engine's Euler-Maruyama transition
 * likelihood (`eulerMaruyamaLogLikelihood`), with every observed transition passed as a path of two points, so the
 * networks see all transitions in one batch.
 * `sampleNeuralSde` rebuilds the two networks and draws paths of the fitted SDE with the engine's `sdeint`.
 */
import { mlp, Tanh, type Params } from 'omai-engine/nn'
import { adam, minimizer } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import {
  eulerMaruyamaLogLikelihood,
  ornsteinUhlenbeck,
  sdeint,
  simulateDiffusion,
  timeGrid,
  type Sde,
} from 'omai-engine/stochastic'
import { add, div, neg, ravel, reshape, softplus, sub, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The true process: mean-reversion rate θ = 2 towards μ = 1; paths over [0, 2] from starts spread over [−1, 3]. */
export const OU_THETA = 2
export const OU_MU = 1
export const HORIZON = 2
/** The grid on which the learned drift and diffusion are drawn. */
export const GRID = Array.from({ length: 61 }, (_, i) => -1.5 + (5 * i) / 60)
/** The smallest diffusion the network can output. */
const FLOOR = 1e-3
const HALF_LOG_2PI = 0.5 * Math.log(2 * Math.PI)

export interface SdeTrainInput {
  readonly sigma: number
  readonly paths: number
  readonly interval: number
  readonly steps: number
  readonly rate: number
  readonly seed: number
}

export interface SdeModels {
  readonly input: SdeTrainInput
  /** The observed paths, one array per path, at `times`. */
  readonly times: number[]
  readonly observed: number[][]
  readonly drift: Float64Array
  readonly diffusion: Float64Array
  /** The learned drift and diffusion on {@link GRID}. */
  readonly driftCurve: number[]
  readonly diffusionCurve: number[]
  /** The final mean negative log-likelihood per transition, up to the constant ½ log 2π. */
  readonly loss: number
  /** θ estimated as minus the least-squares slope of the learned drift over the observed range of states. */
  readonly thetaHat: number
}

const nets = (seed: number) => ({
  drift: mlp([1, 16, 16, 1], { activation: () => new Tanh(), key: keyFromPath(seed, 31) }),
  diffusion: mlp([1, 16, 1], { activation: () => new Tanh(), key: keyFromPath(seed, 32) }),
})
type Nets = ReturnType<typeof nets>
const column = (y: Value) => reshape(y, [-1, 1])
const evaluate = (m: Nets, p: { drift: Params; diffusion: Params }, x: Value) => ({
  f: m.drift.apply(p.drift, x),
  g: add(softplus(m.diffusion.apply(p.diffusion, x)), FLOOR),
})
/** The fitted SDE: both networks on a batch of scalar states `[B]`. */
const fittedSde = (m: Nets, p: { drift: Params; diffusion: Params }): Sde => ({
  drift: (_t: number, y: Value) => reshape(evaluate(m, p, column(y)).f, [-1]),
  diffusion: (_t: number, y: Value) => reshape(evaluate(m, p, column(y)).g, [-1]),
})

export function trainNeuralSde(input: SdeTrainInput, progress: (fraction: number) => void): SdeModels {
  const { sigma, paths, interval, steps, rate, seed } = input
  const count = Math.max(1, Math.round(HORIZON / interval))
  const times = Array.from(timeGrid(count * interval, count))
  const starts = Array.from({ length: paths }, (_, i) => (paths === 1 ? OU_MU : -1 + (4 * i) / (paths - 1)))
  const simulated = simulateDiffusion(
    keyFromPath(seed, 30),
    ornsteinUhlenbeck({ theta: OU_THETA, mu: OU_MU, sigma }),
    starts,
    times,
    { paths },
  )
  const flat = Array.from(toFlat(simulated.values))
  const observed = Array.from({ length: paths }, (_, i) => flat.slice(i * times.length, (i + 1) * times.length))
  // Every transition as a path of two points [X_k, X_{k+1}]: the process is time-homogeneous, so the likelihood is
  // the same as on the whole paths, and the networks run once on all transitions.
  const from: number[] = []
  const pairs: number[][] = []
  for (const path of observed)
    for (let k = 0; k + 1 < path.length; k++) {
      from.push(path[k] ?? 0)
      pairs.push([path[k] ?? 0, path[k + 1] ?? 0])
    }
  const transitions = tensor(pairs)
  const m = nets(seed)
  const loss = (p: { drift: Params; diffusion: Params }) =>
    sub(div(neg(eulerMaruyamaLogLikelihood(fittedSde(m, p), transitions, [0, interval])), pairs.length), HALF_LOG_2PI)
  let params = { drift: m.drift.params, diffusion: m.diffusion.params }
  let value = Number.NaN
  for (const { t, state } of iterate(
    minimizer((p) => loss(p as typeof params), params, adam({ learningRate: rate })),
    { maxSteps: steps },
  )) {
    params = state.params as typeof params
    value = Number(state.value)
    if (t % 10 === 0) progress(Math.min(0.99, t / Math.max(1, steps)))
  }
  const curves = evaluate(m, params, tensor(GRID.map((v) => [v])))
  const driftCurve = Array.from(toFlat(curves.f))
  const diffusionCurve = Array.from(toFlat(curves.g))
  // Minus the least-squares slope of the learned drift over the range of observed states.
  const low = Math.min(...from)
  const high = Math.max(...from)
  const inside = GRID.map((v, i) => [v, driftCurve[i] ?? 0] as const).filter(([v]) => v >= low && v <= high)
  const mx = inside.reduce((s, [v]) => s + v, 0) / Math.max(1, inside.length)
  const my = inside.reduce((s, [, f]) => s + f, 0) / Math.max(1, inside.length)
  const sxy = inside.reduce((s, [v, f]) => s + (v - mx) * (f - my), 0)
  const sxx = inside.reduce((s, [v]) => s + (v - mx) ** 2, 0)
  progress(1)
  return {
    input,
    times,
    observed,
    drift: Float64Array.from(ravel(params.drift).flat),
    diffusion: Float64Array.from(ravel(params.diffusion).flat),
    driftCurve,
    diffusionCurve,
    loss: value,
    thetaHat: sxx > 0 ? -sxy / sxx : Number.NaN,
  }
}

export interface SdeSampleInput {
  readonly seed: number
  readonly drift: Float64Array
  readonly diffusion: Float64Array
  readonly start: number
  readonly draws: number
  readonly sampleSeed: number
}

export interface SdeSamples {
  readonly input: SdeSampleInput
  readonly times: number[]
  readonly paths: number[][]
}

export function sampleNeuralSde(input: SdeSampleInput, progress: (fraction: number) => void): SdeSamples {
  const { seed, start, draws, sampleSeed } = input
  const m = nets(seed)
  const p = {
    drift: ravel(m.drift.params).unravel(Float64Array.from(input.drift)) as Params,
    diffusion: ravel(m.diffusion.params).unravel(Float64Array.from(input.diffusion)) as Params,
  }
  const times = Array.from(timeGrid(HORIZON, 200))
  const result = sdeint(
    keyFromPath(sampleSeed, 33),
    fittedSde(m, p),
    Array.from({ length: draws }, () => start),
    times,
  )
  const flat = Array.from(toFlat(result.values))
  progress(1)
  return {
    input,
    times,
    paths: Array.from({ length: draws }, (_, i) => flat.slice(i * times.length, (i + 1) * times.length)),
  }
}
