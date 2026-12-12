/**
 * Echo state network pieces for the echo-state-networks figure, composed from omai-engine calls. They stand in for a
 * missing engine `echoStateNetwork` (reservoir at a spectral radius, leaky state trajectory, ridge readout and
 * free-running generation): the reservoir matrix is a seeded Gaussian rescaled with the engine's `eigvals`, the state
 * update uses engine tensor operations, the readout is the engine's `ridgePath`, and the errors use the engine's
 * `rootMeanSquaredError` and `std`.
 */
import { namedSystems } from 'omai-engine/dynamics'
import { solveIvp } from 'omai-engine/dynamics/ode'
import { ridgePath } from 'omai-engine/linear'
import { rootMeanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { std } from 'omai-engine/stats'
import { add, linspace, matmul, mul, tanh, tensor, toFlat, type Value, zeros } from 'omai-engine/tensor'
import { spectralRadius } from './recurrent'

/** A fixed random reservoir: recurrent matrix at spectral radius 1 (rescaled per use) and input weights. */
export interface Reservoir {
  readonly units: number
  /** Recurrent weights [N, N] scaled to spectral radius 1. */
  readonly w1: Value
  /** Input weights [N, 2] on [1, u_t], uniform in [−1, 1]. */
  readonly win: Value
}

/** A seeded reservoir of `units` units: dense Gaussian recurrent weights at spectral radius 1, uniform input weights. */
export function makeReservoir(units: number, seed: number): Reservoir {
  const r = new Generator(keyFromPath(seed, units))
  const g = r.normal([units, units])
  const win = add(mul(2, r.uniform([units, 2])), -1)
  return { units, w1: mul(1 / spectralRadius(g), g), win }
}

/** The knobs of one run: spectral radius ρ, leak rate α in (0, 1], input scale σ. */
export interface ReservoirKnobs {
  readonly rho: number
  readonly leak: number
  readonly inputScale: number
}

/** One leaky update x' = (1 − α) x + α tanh(σ W_in [1, u] + ρ W₁ x). */
function step(res: Reservoir, knobs: ReservoirKnobs, x: Value, u: number): Value {
  const drive = add(mul(knobs.inputScale, matmul(res.win, tensor([1, u]))), mul(knobs.rho, matmul(res.w1, x)))
  return add(mul(1 - knobs.leak, x), mul(knobs.leak, tanh(drive)))
}

/** The reservoir states x_1 … x_T ([T][N]) driven by the inputs u_1 … u_T from x_0 = 0. */
export function reservoirStates(res: Reservoir, knobs: ReservoirKnobs, inputs: readonly number[]): number[][] {
  let x: Value = zeros([res.units])
  return inputs.map((u) => {
    x = step(res, knobs, x, u)
    return toFlat(x)
  })
}

/** The readout features [1, u_t, x_t] of each step. */
const features = (inputs: readonly number[], states: readonly (readonly number[])[]) =>
  states.map((x, t) => [1, inputs[t] ?? 0, ...x])

/** Ridge readout weights for targets from the features [1, u_t, x_t], penalty λ on all weights (engine `ridgePath`). */
export function fitReadout(
  inputs: readonly number[],
  states: readonly (readonly number[])[],
  targets: readonly number[],
  lambda: number,
): number[] {
  const { coefs } = ridgePath({ x: features(inputs, states), y: [...targets] }, [lambda], false)
  return [...(coefs[0] ?? [])]
}

/** The readout applied to features [1, u, x]. */
export function readout(weights: readonly number[], u: number, x: readonly number[]): number {
  let y = (weights[0] ?? 0) + (weights[1] ?? 0) * u
  for (let i = 0; i < x.length; i++) y += (weights[i + 2] ?? 0) * (x[i] ?? 0)
  return y
}

/** The whole recipe on one series: washout, ridge fit on the training span, then a test span. */
export interface EsnRun {
  /** Readout predictions of u_{t+1} over the training span (teacher forced). */
  readonly trainPrediction: number[]
  /** Predictions over the test span: teacher forced (each step reads the true u_t) or free running (reads its own). */
  readonly testPrediction: number[]
  /** A few reservoir units over the training and test spans. */
  readonly traces: number[][]
  readonly trainNrmse: number
  readonly testNrmse: number
  /** Test steps before the error first exceeds 0.4 standard deviations of the series. */
  readonly validSteps: number
  readonly weightNorm: number
}

/**
 * Washout, fit and test of an echo state network that predicts the next value of a scalar series. `series` holds
 * washout + train + test + 1 values; the readout is fitted to the train span; the test span runs teacher forced or free.
 */
export function runEsn(
  res: Reservoir,
  knobs: ReservoirKnobs,
  series: readonly number[],
  spans: { readonly washout: number; readonly train: number; readonly test: number },
  lambda: number,
  freeRunning: boolean,
  traceUnits = 5,
): EsnRun {
  const { washout, train, test } = spans
  const inputs = series.slice(0, washout + train)
  const states = reservoirStates(res, knobs, inputs)
  const fitInputs = inputs.slice(washout)
  const fitStates = states.slice(washout)
  const fitTargets = series.slice(washout + 1, washout + train + 1)
  const w = fitReadout(fitInputs, fitStates, fitTargets, lambda)
  const trainPrediction = fitStates.map((x, t) => readout(w, fitInputs[t] ?? 0, x))

  // Test: continue the trajectory from the last training state.
  let x: Value = tensor(states[states.length - 1] ?? new Array<number>(res.units).fill(0))
  let u = series[washout + train] ?? 0
  const testPrediction: number[] = []
  const testStates: number[][] = []
  for (let k = 0; k < test; k++) {
    x = step(res, knobs, x, u)
    const flat = toFlat(x)
    testStates.push(flat)
    const y = readout(w, u, flat)
    testPrediction.push(y)
    u = freeRunning ? y : (series[washout + train + k + 1] ?? 0)
  }

  const truthTrain = fitTargets
  const truthTest = series.slice(washout + train + 1, washout + train + test + 1)
  const sd = std(series)
  const rmse = (prediction: readonly number[], truth: readonly number[]) =>
    rootMeanSquaredError([...truth], [...prediction]).estimate.value
  const firstBad = testPrediction.findIndex((y, k) => Math.abs(y - (truthTest[k] ?? 0)) > 0.4 * sd)
  const all = [...fitStates, ...testStates]
  return {
    trainPrediction,
    testPrediction,
    traces: Array.from({ length: Math.min(traceUnits, res.units) }, (_, i) => all.map((s) => s[i] ?? 0)),
    trainNrmse: rmse(trainPrediction, truthTrain) / sd,
    testNrmse: rmse(testPrediction, truthTest) / sd,
    validSteps: firstBad < 0 ? test : firstBad,
    weightNorm: Math.hypot(...w),
  }
}

/** Washout, test length and sampling step of the figure's Lorenz forecast. */
export const ESN_WASHOUT = 100
export const ESN_TEST = 300
export const ESN_DT = 0.02

/** Input of {@link esnStudy}: reservoir size, spectral radius, leak, ridge penalty, training length, test mode. */
export interface EsnInput {
  readonly units: number
  readonly rho: number
  readonly leak: number
  readonly lambda: number
  readonly train: number
  readonly freeRunning: boolean
}

/** Output of {@link esnStudy}: the series over the train and test spans beside the network's predictions. */
export interface EsnResult extends EsnRun {
  /** The true next values over the train span, then over the test span. */
  readonly truth: number[]
  readonly train: number
}

const seriesCache = new Map<number, number[]>()
const reservoirCache = new Map<number, Reservoir>()

/**
 * The echo-state-network figure's run: a seeded reservoir of `units` units, driven by the Lorenz x coordinate, its
 * readout fitted by ridge regression to predict the next sample over `train` steps after a washout of 100, then tested
 * on the next 300 steps, teacher forced or free running.
 */
export function esnStudy(input: EsnInput): EsnResult {
  const total = ESN_WASHOUT + input.train + ESN_TEST + 1
  let series = seriesCache.get(total)
  if (!series) {
    series = lorenzSeries(total, ESN_DT)
    seriesCache.set(total, series)
  }
  let res = reservoirCache.get(input.units)
  if (!res) {
    res = makeReservoir(input.units, 1)
    reservoirCache.set(input.units, res)
  }
  const run = runEsn(
    res,
    { rho: input.rho, leak: input.leak, inputScale: 0.5 },
    series,
    { washout: ESN_WASHOUT, train: input.train, test: ESN_TEST },
    input.lambda,
    input.freeRunning,
  )
  return { ...run, truth: series.slice(ESN_WASHOUT + 1, total), train: input.train }
}

/**
 * The x coordinate of the Lorenz system (σ = 10, ρ = 28, β = 8/3) sampled every `dt` time units after a transient,
 * divided by 20 so that it lies roughly in [−1, 1]; integrated with the engine's `solveIvp`.
 */
export function lorenzSeries(samples: number, dt = 0.02, transient = 10): number[] {
  const system = namedSystems.lorenz
  const t0 = transient
  const t1 = transient + (samples - 1) * dt
  const tEval = toFlat(linspace(t0, t1, samples))
  const sol = solveIvp(system.field, [0, t1], [...system.y0], { tEval, rtol: 1e-9, atol: 1e-9 })
  const flat = toFlat(sol.y)
  const dim = flat.length / samples
  return Array.from({ length: samples }, (_, i) => (flat[i * dim] ?? 0) / 20)
}
