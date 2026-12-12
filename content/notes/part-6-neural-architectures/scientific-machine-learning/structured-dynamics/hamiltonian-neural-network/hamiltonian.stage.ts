/**
 * The Hamiltonian neural network figure's runs, in the site's stage worker. `trainPendulumModels` fits a plain
 * neural ODE field (a tanh `mlp` from (q, p) to (dq/dt, dp/dt)) and an engine `HamiltonianNet` (a tanh `mlp` for
 * H(q, p), whose symplectic gradient is the field) to the same noisy pendulum observations with `fit` and Adam, and
 * returns both parameter vectors. `rolloutPendulum` rebuilds the two models from those vectors and integrates them,
 * and the true pendulum, from one start with the chosen fixed-step solver.
 */
import { xy } from 'omai-engine/data'
import { odeSolver } from 'omai-engine/dynamics/ode'
import { mse } from 'omai-engine/losses'
import { fit, mlp, Tanh, type Params } from 'omai-engine/nn'
import { HamiltonianNet } from 'omai-engine/nn/blocks'
import { adam } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { ravel, tensor, toFlat } from 'omai-engine/tensor'
import { pendulumEnergy, pendulumField, pendulumSamples, referenceSolve } from '../_shared/mechanics'

export type PendulumSolver = 'Euler' | 'RK4' | 'ImplicitMidpoint'

/** Hidden widths of both networks. */
const HIDDEN = [32, 32]
/** The training set: 20 paths from the bottom with energies in [0.2, 1.4], 10 observations 0.6 apart. */
const PATHS = 20
const PER_PATH = 10
const SPACING = 0.6
export const ENERGIES: [number, number] = [0.2, 1.4]

export interface PendulumTrainInput {
  readonly noise: number
  readonly steps: number
  readonly rate: number
  readonly seed: number
}

export interface PendulumModels {
  readonly input: PendulumTrainInput
  /** The observed states, for drawing. */
  readonly q: number[]
  readonly p: number[]
  readonly baseline: Float64Array
  readonly hnn: Float64Array
  /** The final training mean squared error of each model. */
  readonly baselineLoss: number
  readonly hnnLoss: number
}

const models = (seed: number) => ({
  baseline: mlp([2, ...HIDDEN, 2], { activation: () => new Tanh(), key: keyFromPath(seed, 10) }),
  hnn: new HamiltonianNet(1, {
    energy: mlp([2, ...HIDDEN, 1], { activation: () => new Tanh(), key: keyFromPath(seed, 11) }),
  }),
})

export function trainPendulumModels(input: PendulumTrainInput, progress: (fraction: number) => void): PendulumModels {
  const { noise, steps, rate, seed } = input
  const data = pendulumSamples({ seed, paths: PATHS, perPath: PER_PATH, spacing: SPACING, noise, energies: ENERGIES })
  const m = models(seed)
  const set = xy(data.states, data.derivatives)
  const run = <M extends typeof m.baseline | typeof m.hnn>(model: M, offset: number) =>
    fit(model, set, {
      loss: (p, target) => mse(p, target),
      phases: [{ optimizer: adam({ learningRate: rate }), steps }],
      batchSize: data.states.length,
      key: keyFromPath(seed, 12 + offset),
      callbacks: [
        {
          name: 'progress',
          onBatchEnd: (ctx: { step: number }) => progress(Math.min(0.99, (offset + ctx.step / Math.max(1, steps)) / 2)),
        },
      ],
    })
  const b = run(m.baseline, 0)
  const h = run(m.hnn, 1)
  progress(1)
  return {
    input,
    q: data.states.map((s) => s[0] ?? 0),
    p: data.states.map((s) => s[1] ?? 0),
    baseline: Float64Array.from(ravel(b.params).flat),
    hnn: Float64Array.from(ravel(h.params).flat),
    baselineLoss: b.losses[b.losses.length - 1] ?? Number.NaN,
    hnnLoss: h.losses[h.losses.length - 1] ?? Number.NaN,
  }
}

export interface PendulumRolloutInput {
  readonly seed: number
  readonly baseline: Float64Array
  readonly hnn: Float64Array
  readonly start: readonly [number, number]
  readonly solver: PendulumSolver
  readonly dt: number
  readonly horizon: number
}

export interface Trajectory {
  readonly q: number[]
  readonly p: number[]
  /** The true energy H(q, p) along the trajectory. */
  readonly energy: number[]
}

export interface PendulumRollout {
  readonly input: PendulumRolloutInput
  readonly times: number[]
  readonly truth: Trajectory
  readonly baseline: Trajectory
  readonly hnn: Trajectory
  /** The HNN's own energy H_θ along its trajectory, shifted to equal the true energy at the start. */
  readonly learnedEnergy: number[]
}

const unflatten = (params: Params, flat: Float64Array) => ravel(params).unravel(Float64Array.from(flat)) as Params

/** Rows of [q, p] to a trajectory with its true energy; a state that left the plot is cut off (NaN). */
function trajectory(rows: number[][]): Trajectory {
  let gone = false
  const q: number[] = []
  const p: number[] = []
  const energy: number[] = []
  for (const [a = Number.NaN, b = Number.NaN] of rows) {
    if (!gone && !(Math.abs(a) < 20 && Math.abs(b) < 20)) gone = true
    q.push(gone ? Number.NaN : a)
    p.push(gone ? Number.NaN : b)
    energy.push(gone ? Number.NaN : pendulumEnergy(a, b))
  }
  return { q, p, energy }
}

export function rolloutPendulum(input: PendulumRolloutInput, progress: (fraction: number) => void): PendulumRollout {
  const { seed, start, solver, dt, horizon } = input
  const m = models(seed)
  const bp = unflatten(m.baseline.params, input.baseline)
  const hp = unflatten(m.hnn.params, input.hnn)
  const n = Math.max(1, Math.round(horizon / dt))
  const times = Array.from({ length: n + 1 }, (_, k) => k * dt)
  const solve = odeSolver(solver, { dt })
  const rows = (states: ReturnType<typeof solve>) => states.map((s) => Array.from(toFlat(s)))
  const truth = trajectory(referenceSolve(pendulumField, start, times))
  progress(0.2)
  let baselineRows: number[][]
  try {
    baselineRows = rows(solve((_t, y) => m.baseline.apply(bp, y), tensor([[...start]]), times))
  } catch {
    baselineRows = times.map(() => [Number.NaN, Number.NaN])
  }
  progress(0.4)
  const hnnRows = rows(solve((_t, y) => m.hnn.apply(hp, y), tensor([[...start]]), times))
  progress(0.9)
  const learned = Array.from(toFlat(m.hnn.energy(hp, tensor(hnnRows))))
  const shift = pendulumEnergy(start[0], start[1]) - (learned[0] ?? 0)
  progress(1)
  return {
    input,
    times,
    truth,
    baseline: trajectory(baselineRows),
    hnn: trajectory(hnnRows),
    learnedEnergy: learned.map((e) => e + shift),
  }
}
