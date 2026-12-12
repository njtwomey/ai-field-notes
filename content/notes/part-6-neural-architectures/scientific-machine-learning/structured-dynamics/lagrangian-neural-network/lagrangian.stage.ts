/**
 * The Lagrangian neural network figure's runs, in the site's stage worker. `trainBeadModels` fits two models to the
 * same noisy observations of a bead sliding on the wire y = x²/2: a Lagrangian network (a softplus `mlp` for L(x, v),
 * whose Euler-Lagrange acceleration from the engine's batched `lagrangianAccelerations` is the prediction) and a
 * Hamiltonian network that wrongly takes the velocity v for the canonical momentum (an engine `HamiltonianNet` fitted
 * to (dx/dt, dv/dt) = (v, a)). Both are trained by Adam with `minimizer` and then L-BFGS. `rolloutBead` rebuilds the
 * two from their parameter vectors and integrates them, and the true bead, from one start with RK4.
 */
import { lagrangianAccelerations, lagrangianEnergies } from 'omai-engine/dynamics'
import { odeSolver } from 'omai-engine/dynamics/ode'
import { mlp, Softplus, Tanh, type Params } from 'omai-engine/nn'
import { HamiltonianNet } from 'omai-engine/nn/blocks'
import { adam, lbfgsAlgorithm, minimizer } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { concat, mean, ravel, sliceAxis, square, sub, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { beadEnergy, beadField, beadSamples, referenceSolve } from '../_shared/mechanics'

/** The training set: 16 slides from the bottom with energies in [0.1, 1], each seen 8 times 0.7 apart. */
const PATHS = 16
const PER_PATH = 8
const SPACING = 0.7
export const BEAD_ENERGIES: [number, number] = [0.1, 1]

export interface BeadTrainInput {
  readonly noise: number
  /** Adam steps, then L-BFGS steps. */
  readonly steps: number
  readonly lbfgs: number
  readonly rate: number
  readonly seed: number
}

export interface BeadModels {
  readonly input: BeadTrainInput
  /** The observed states, for drawing. */
  readonly x: number[]
  readonly v: number[]
  readonly lnn: Float64Array
  readonly hnn: Float64Array
  /** The final training mean squared error of each model (on the acceleration for the Lagrangian network, on both
   * derivatives for the Hamiltonian one). */
  readonly lnnLoss: number
  readonly hnnLoss: number
}

const models = (seed: number) => ({
  lnn: mlp([2, 16, 16, 1], { activation: () => new Softplus(), key: keyFromPath(seed, 20) }),
  hnn: new HamiltonianNet(1, {
    energy: mlp([2, 16, 16, 1], { activation: () => new Tanh(), key: keyFromPath(seed, 21) }),
  }),
})

/** Adam for `steps`, then L-BFGS for at most `lbfgs` steps, from `params`. */
function train(
  loss: (p: Params) => Value,
  params: Params,
  options: { readonly rate: number; readonly steps: number; readonly lbfgs: number },
  report: (fraction: number) => void,
) {
  const { rate, steps, lbfgs } = options
  const total = Math.max(1, steps + lbfgs)
  let last = { params, value: Number.NaN }
  for (const { t, state } of iterate(
    minimizer((p) => loss(p as Params), params, adam({ learningRate: rate })),
    { maxSteps: steps },
  )) {
    last = { params: state.params as Params, value: Number(state.value) }
    if (t % 10 === 0) report(t / total)
  }
  const { unravel } = ravel(last.params)
  for (const { t, state, status } of iterate(lbfgsAlgorithm(loss, last.params), { maxSteps: lbfgs })) {
    if (Number.isFinite(state.value)) last = { params: unravel(state.x) as Params, value: Number(state.value) }
    if (t % 10 === 0) report((steps + t) / total)
    if (status !== undefined) break
  }
  return last
}

export function trainBeadModels(input: BeadTrainInput, progress: (fraction: number) => void): BeadModels {
  const { noise, steps, lbfgs, rate, seed } = input
  const data = beadSamples({ seed, paths: PATHS, perPath: PER_PATH, spacing: SPACING, noise, energies: BEAD_ENERGIES })
  const m = models(seed)
  const states = tensor(data.states)
  const acc = tensor(data.accelerations.map((a) => [a]))
  const derivatives = concat([sliceAxis(states, -1, 1, 2), acc], -1)
  const l = train(
    (p) =>
      mean(
        square(
          sub(
            lagrangianAccelerations((s) => m.lnn.apply(p, s), states),
            acc,
          ),
        ),
      ),
    m.lnn.params,
    { rate, steps, lbfgs },
    (f) => progress(0.7 * f),
  )
  const h = train(
    (p) => mean(square(sub(m.hnn.apply(p, states), derivatives))),
    m.hnn.params,
    { rate, steps, lbfgs },
    (f) => progress(0.7 + 0.29 * f),
  )
  progress(1)
  return {
    input,
    x: data.states.map((s) => s[0] ?? 0),
    v: data.states.map((s) => s[1] ?? 0),
    lnn: Float64Array.from(ravel(l.params).flat),
    hnn: Float64Array.from(ravel(h.params).flat),
    lnnLoss: l.value,
    hnnLoss: h.value,
  }
}

export interface BeadRolloutInput {
  readonly seed: number
  readonly lnn: Float64Array
  readonly hnn: Float64Array
  readonly start: readonly [number, number]
  readonly dt: number
  readonly horizon: number
}

export interface BeadTrajectory {
  readonly x: number[]
  readonly v: number[]
  /** The true energy E(x, v) along the trajectory. */
  readonly energy: number[]
}

export interface BeadRollout {
  readonly input: BeadRolloutInput
  readonly times: number[]
  readonly truth: BeadTrajectory
  readonly lnn: BeadTrajectory
  readonly hnn: BeadTrajectory
  /** The Lagrangian network's own energy v ∂L_θ/∂v − L_θ along its trajectory, shifted to equal the true energy at
   * the start. */
  readonly learnedEnergy: number[]
}

const unflatten = (params: Params, flat: Float64Array) => ravel(params).unravel(Float64Array.from(flat)) as Params

function trajectory(rows: number[][]): BeadTrajectory {
  let gone = false
  const x: number[] = []
  const v: number[] = []
  const energy: number[] = []
  for (const [a = Number.NaN, b = Number.NaN] of rows) {
    if (!gone && !(Math.abs(a) < 20 && Math.abs(b) < 20)) gone = true
    x.push(gone ? Number.NaN : a)
    v.push(gone ? Number.NaN : b)
    energy.push(gone ? Number.NaN : beadEnergy(a, b))
  }
  return { x, v, energy }
}

export function rolloutBead(input: BeadRolloutInput, progress: (fraction: number) => void): BeadRollout {
  const { seed, start, dt, horizon } = input
  const m = models(seed)
  const lp = unflatten(m.lnn.params, input.lnn)
  const hp = unflatten(m.hnn.params, input.hnn)
  const n = Math.max(1, Math.round(horizon / dt))
  const times = Array.from({ length: n + 1 }, (_, k) => k * dt)
  const solve = odeSolver('RK4', { dt })
  const rows = (states: Value[]) => states.map((s) => Array.from(toFlat(s)))
  const truth = trajectory(referenceSolve(beadField, start, times))
  progress(0.1)
  const lagrangian = (s: Value) => m.lnn.apply(lp, s)
  const safely = (run: () => number[][]) => {
    try {
      return run()
    } catch {
      return times.map(() => [Number.NaN, Number.NaN])
    }
  }
  const lnnRows = safely(() =>
    rows(
      solve(
        (_t, y) => concat([sliceAxis(y, -1, 1, 2), lagrangianAccelerations(lagrangian, y)], -1),
        tensor([[...start]]),
        times,
      ),
    ),
  )
  progress(0.8)
  const hnnRows = safely(() => rows(solve((_t, y) => m.hnn.apply(hp, y), tensor([[...start]]), times)))
  const finite = lnnRows.map((r) => (r.every(Number.isFinite) ? r : [0, 0]))
  const learned = Array.from(toFlat(lagrangianEnergies(lagrangian, tensor(finite))))
  const shift = beadEnergy(start[0], start[1]) - (learned[0] ?? 0)
  progress(1)
  return {
    input,
    times,
    truth,
    lnn: trajectory(lnnRows),
    hnn: trajectory(hnnRows),
    learnedEnergy: learned.map((e, i) => (lnnRows[i]?.every(Number.isFinite) ? e + shift : Number.NaN)),
  }
}
