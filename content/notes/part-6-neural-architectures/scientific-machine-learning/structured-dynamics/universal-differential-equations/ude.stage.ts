/**
 * The universal differential equation figure's training run, in the site's stage worker. Noisy Lotka-Volterra
 * observations on [0, 3] are smoothed with the engine's `smoothingSpline` (GCV), whose derivative gives the
 * collocation targets. Two models are fitted to them by Adam then L-BFGS: a neural ODE (a tanh `mlp` for the whole
 * field) and a UDE (the known terms αx and −δy plus the same network for the rest). Both are rolled out to t = 10.
 */
import { odeSolver } from 'omai-engine/dynamics/ode'
import { mlp, Tanh, type Params } from 'omai-engine/nn'
import { adam, lbfgsAlgorithm, minimizer } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { smoothingSpline } from 'omai-engine/stats/smoothing'
import { add, mean, ravel, square, sub, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { referenceSolve } from '../_shared/mechanics'
import {
  boundedRows,
  LV,
  LV_START,
  lotkaField,
  lotkaKnown,
  ROLL_DT,
  ROLL_TIMES,
  TRAIN_TIMES,
} from '../_shared/lotka-volterra'

export interface UdeTrainInput {
  /** Noise standard deviation as a fraction of each state's mean absolute value. */
  readonly noise: number
  readonly steps: number
  readonly lbfgs: number
  readonly rate: number
  readonly seed: number
}

export interface UdeModels {
  readonly input: UdeTrainInput
  readonly observed: number[][]
  readonly smoothed: number[][]
  /** The UDE network's output at the smoothed states: its estimate of the missing terms. */
  readonly learnedMissing: number[][]
  /** The true missing terms (−βxy, γxy) at the smoothed states. */
  readonly trueMissing: number[][]
  readonly truth: number[][]
  readonly node: number[][]
  readonly ude: number[][]
  readonly nodeLoss: number
  readonly udeLoss: number
}

function fitTo(
  loss: (p: Params) => Value,
  params: Params,
  options: { readonly rate: number; readonly steps: number; readonly lbfgs: number },
  report: (fraction: number) => void,
) {
  const total = Math.max(1, options.steps + options.lbfgs)
  let last = { params, value: Number.NaN }
  const run = minimizer((p) => loss(p as Params), params, adam({ learningRate: options.rate }))
  for (const { t, state } of iterate(run, { maxSteps: options.steps })) {
    last = { params: state.params as Params, value: Number(state.value) }
    if (t % 10 === 0) report(t / total)
  }
  const { unravel } = ravel(last.params)
  for (const { t, state, status } of iterate(lbfgsAlgorithm(loss, last.params), { maxSteps: options.lbfgs })) {
    if (Number.isFinite(state.value)) last = { params: unravel(state.x) as Params, value: Number(state.value) }
    if (t % 10 === 0) report((options.steps + t) / total)
    if (status !== undefined) break
  }
  return last
}

export function trainUde(input: UdeTrainInput, progress: (fraction: number) => void): UdeModels {
  const { noise, steps, lbfgs, rate, seed } = input
  const clean = referenceSolve(lotkaField, LV_START, TRAIN_TIMES)
  const scale = [0, 1].map((j) => clean.reduce((s, r) => s + Math.abs(r[j] ?? 0), 0) / clean.length)
  const z = toFlat(new Generator(keyFromPath(seed, 40)).normal([clean.length, 2]))
  const observed = clean.map((r, i) => r.map((v, j) => v + noise * (scale[j] ?? 1) * (z[2 * i + j] ?? 0)))
  const splines = [0, 1].map((j) =>
    smoothingSpline(
      TRAIN_TIMES,
      observed.map((r) => r[j] ?? 0),
    ),
  )
  const values = splines.map((s) => Array.from(toFlat(s.spline.evaluate(TRAIN_TIMES))))
  const slopes = splines.map((s) => Array.from(toFlat(s.spline.evaluate(TRAIN_TIMES, 1))))
  const smoothed = TRAIN_TIMES.map((_, i) => [values[0]?.[i] ?? 0, values[1]?.[i] ?? 0])
  const states = tensor(smoothed)
  const targets = tensor(TRAIN_TIMES.map((_, i) => [slopes[0]?.[i] ?? 0, slopes[1]?.[i] ?? 0]))
  const nodeNet = mlp([2, 16, 16, 2], { activation: () => new Tanh(), key: keyFromPath(seed, 41) })
  const udeNet = mlp([2, 16, 16, 2], { activation: () => new Tanh(), key: keyFromPath(seed, 42) })
  const options = { rate, steps, lbfgs }
  const node = fitTo(
    (p) => mean(square(sub(nodeNet.apply(p, states), targets))),
    nodeNet.params,
    options,
    (f) => progress(0.4 * f),
  )
  const ude = fitTo(
    (p) => mean(square(sub(add(lotkaKnown(states), udeNet.apply(p, states)), targets))),
    udeNet.params,
    options,
    (f) => progress(0.4 + 0.4 * f),
  )
  const learnedMissing = Array.from({ length: smoothed.length }, (_, i) => {
    const out = toFlat(udeNet.apply(ude.params, tensor([smoothed[i] ?? [0, 0]])))
    return [out[0] ?? 0, out[1] ?? 0]
  })
  const trueMissing = smoothed.map(([x = 0, y = 0]) => [-LV.beta * x * y, LV.gamma * x * y])
  const solve = odeSolver('RK4', { dt: ROLL_DT })
  const start = tensor([[...LV_START]])
  const nodeRoll = boundedRows(() => solve((_t, y) => nodeNet.apply(node.params, y), start, ROLL_TIMES))
  progress(0.9)
  const udeRoll = boundedRows(() =>
    solve((_t, y) => add(lotkaKnown(y), udeNet.apply(ude.params, y)), start, ROLL_TIMES),
  )
  progress(1)
  return {
    input,
    observed,
    smoothed,
    learnedMissing,
    trueMissing,
    truth: referenceSolve(lotkaField, LV_START, ROLL_TIMES),
    node: nodeRoll,
    ude: udeRoll,
    nodeLoss: node.value,
    udeLoss: ude.value,
  }
}
