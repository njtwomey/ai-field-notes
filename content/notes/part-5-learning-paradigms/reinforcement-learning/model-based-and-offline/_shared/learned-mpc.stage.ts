/**
 * The figure of the note on model-predictive control with learned models, in the site's stage worker. A one-step
 * dynamics model of the pendulum (omai `pendulumDynamics`, gymnasium's Pendulum: angle θ with 0 upright, angular
 * velocity ω, torque u in [−2, 2], 0.05 s per step) is learned from transitions under random torques: a tanh `mlp` from
 * (cos θ, sin θ, ω / 8, u / 2) to the change (Δθ, Δω), fitted with `fit` and Adam, one network per ensemble member
 * (different seeds), whose predictions are averaged. The learned model is wrapped as an omai `ControlModel` with the
 * pendulum's known cost, and omai's `mpcAgent` plans with the cross-entropy method in it at every step, from the
 * hanging position. The same agent planning in the exact `pendulumModel` is the reference. For the learned run each
 * decision's plan is also rolled out in the learned model and in the true pendulum, to show what the planner believed.
 */
import { mpcAgent } from 'omai-engine/agents'
import { xy } from 'omai-engine/data'
import { type ControlModel, pendulumDynamics, pendulumModel } from 'omai-engine/environments'
import { mse } from 'omai-engine/losses'
import { fit, mlp, type Params, Tanh } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, concat, cos, fromStorage, mul, sin, sliceAxis, toFlat, type Value } from 'omai-engine/tensor'

const HIDDEN = [32, 32]
/** Steps per collected episode of random torques. */
const EPISODE = 50
/** Control steps of the swing-up (5 s). */
export const STEPS = 100
/** Candidate sequences and iterations of the cross-entropy method at each decision. */
const POPULATION = 32
const ITERATIONS = 3

export interface LearnedMpcInput {
  /** Transitions of random-torque data the model is fitted to. */
  readonly transitions: number
  /** Adam steps per member. */
  readonly steps: number
  readonly members: number
  /** Planning horizon in steps. */
  readonly horizon: number
  /** Where the data episodes start: anywhere on the circle, or near the hanging position only. */
  readonly start: DataStart
  readonly seed: number
}

export type DataStart = 'anywhere' | 'hanging'

export interface LearnedMpcResult {
  readonly input: LearnedMpcInput
  /** Steps 0 … STEPS. */
  readonly k: number[]
  /** The wrapped angle (radians, 0 upright) under MPC with the exact model and with the learned model. */
  readonly exact: number[]
  readonly learned: number[]
  /** The torques applied by each controller. */
  readonly exactTorque: number[]
  readonly learnedTorque: number[]
  /** Returns (minus the summed cost) of the two swing-ups. */
  readonly exactReturn: number
  readonly learnedReturn: number
  /** At each decision of the learned run: the plan's angles as the learned model predicts them and as they happen. */
  readonly imagined: number[][]
  readonly actual: number[][]
  /** The plan's return predicted by the learned model and obtained on the true pendulum, per decision. */
  readonly predictedReturn: number[]
  readonly actualReturn: number[]
  /** The final one-step training loss of each member (normalised units). */
  readonly loss: number[]
}

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a))
const row = (th: number, om: number, u: number) => [Math.cos(th), Math.sin(th), om / 8, u / 2]
const cost = (th: number, om: number, u: number) => wrap(th) ** 2 + 0.1 * om * om + 0.001 * u * u
const toState = (o: readonly number[]) => [Math.atan2(o[1] ?? 0, o[0] ?? 1), o[2] ?? 0]
const f64 = (xs: readonly number[], shape: number[]) => fromStorage(Float64Array.from(xs), shape, 'float64')

/** Episodes of random torques from random starts: rows of model input and the observed change of state. */
function collect(n: number, start: DataStart, seed: number) {
  const x: number[][] = []
  const y: number[][] = []
  const g = new Generator(keyFromPath(seed, 1))
  while (x.length < n) {
    const [a = 0, b = 0] = g.uniform([2]).data
    let th = start === 'anywhere' ? (2 * a - 1) * Math.PI : Math.PI + 0.4 * (2 * a - 1)
    let om = start === 'anywhere' ? 2 * b - 1 : 0.5 * (2 * b - 1)
    const us = g.uniform([EPISODE]).data
    for (let t = 0; t < EPISODE && x.length < n; t++) {
      const u = 4 * (us[t] ?? 0.5) - 2
      const next = pendulumDynamics([th, om], u).state
      x.push(row(th, om, u))
      y.push([next[0] - th, next[1] - om])
      th = next[0]
      om = next[1]
    }
  }
  return { x, y }
}

/** A learned ensemble as a `ControlModel`: batched states [P, 2] and torques [P, 1], the members' mean step. */
function learnedModel(net: ReturnType<typeof mlp>, members: readonly Params[]): ControlModel {
  const exact = pendulumModel()
  return {
    ...exact,
    id: 'Pendulum-v1-learned',
    dynamics: (x: Value, u: Value) => {
      const th = sliceAxis(x, -1, 0, 1)
      const om = sliceAxis(x, -1, 1, 2)
      const features = concat([cos(th), sin(th), mul(om, 1 / 8), mul(u, 1 / 2)], -1)
      let delta: Value | undefined
      for (const p of members) {
        const d = net.apply(p, features)
        delta = delta === undefined ? d : add(delta, d)
      }
      return add(x, mul(delta ?? 0, 1 / Math.max(1, members.length)))
    },
  }
}

/** The angles and return of a plan from one state, in the learned model and on the true pendulum. */
function comparePlan(model: ControlModel, start: readonly number[], plan: readonly (readonly number[])[]) {
  let x = [start[0] ?? 0, start[1] ?? 0]
  let y = [...x]
  const imagined = [wrap(x[0] ?? 0)]
  const actual = [wrap(y[0] ?? 0)]
  let predicted = 0
  let obtained = 0
  for (const a of plan) {
    const u = Math.min(2, Math.max(-2, a[0] ?? 0))
    predicted -= cost(x[0] ?? 0, x[1] ?? 0, u)
    obtained -= cost(y[0] ?? 0, y[1] ?? 0, u)
    x = toFlat(model.dynamics(f64(x, [1, 2]), f64([u], [1, 1])))
    const next = pendulumDynamics([y[0] ?? 0, y[1] ?? 0], u).state
    y = [next[0], next[1]]
    imagined.push(wrap(x[0] ?? 0))
    actual.push(wrap(y[0] ?? 0))
  }
  return { imagined, actual, predicted, obtained }
}

/** One swing-up from the hanging position with omai's CEM `mpcAgent` planning in `model`. */
function swingUp(
  model: ControlModel,
  horizon: number,
  seed: number,
  onDecision?: (state: readonly number[], plan: readonly (readonly number[])[]) => void,
) {
  const agent = mpcAgent(model, { planner: 'cem', horizon, population: POPULATION, iterations: ITERATIONS, toState })
  let s = agent.init(keyFromPath(seed, 30))
  let state: readonly [number, number] = [Math.PI, 0]
  let obs = [Math.cos(state[0]), Math.sin(state[0]), state[1]]
  // Plan for the start: a transition that ends in the start state makes the agent plan there.
  s = agent.learn(
    s,
    { observation: obs, action: [0], reward: 0, nextObservation: obs, terminated: false, truncated: false },
    keyFromPath(seed, 31),
  )
  const angle = [wrap(state[0])]
  const torque: number[] = []
  let ret = 0
  for (let t = 0; t < STEPS; t++) {
    if (onDecision && s.plan) onDecision(state, s.plan)
    const a = agent.act(s, obs, keyFromPath(seed, 32, t))
    const u = Math.min(2, Math.max(-2, a[0] ?? 0))
    ret -= cost(state[0], state[1], u)
    state = pendulumDynamics(state, u).state
    const next = [Math.cos(state[0]), Math.sin(state[0]), state[1]]
    s = agent.learn(
      s,
      { observation: obs, action: a, reward: 0, nextObservation: next, terminated: false, truncated: false },
      keyFromPath(seed, 33, t),
    )
    obs = next
    angle.push(wrap(state[0]))
    torque.push(u)
  }
  return { angle, torque, ret }
}

export function learnedMpcStudy(inp: LearnedMpcInput, progress: (fraction: number) => void): LearnedMpcResult {
  const { transitions, steps, members, horizon, start, seed } = inp
  const data = collect(transitions, start, seed)
  const set = xy(data.x, data.y)
  const net = mlp([4, ...HIDDEN, 2], { activation: () => new Tanh(), key: keyFromPath(seed, 10) })
  const params: Params[] = []
  const loss: number[] = []
  for (let m = 0; m < members; m++) {
    const model = mlp([4, ...HIDDEN, 2], { activation: () => new Tanh(), key: keyFromPath(seed, 10, m) })
    const r = fit(model, set, {
      loss: (p, target) => mse(p, target),
      phases: [{ optimizer: adam({ learningRate: 0.01 }), steps }],
      batchSize: 64,
      key: keyFromPath(seed, 20, m),
      callbacks: [
        {
          name: 'progress',
          onBatchEnd: (ctx: { step: number }) =>
            progress(Math.min(0.5, (0.5 * (m + ctx.step / Math.max(1, steps))) / members)),
        },
      ],
    })
    loss.push(r.losses[r.losses.length - 1] ?? Number.NaN)
    params.push(r.params as Params)
  }
  const model = learnedModel(net, params)
  const exactRun = swingUp(pendulumModel(), horizon, seed)
  progress(0.6)
  const imagined: number[][] = []
  const actual: number[][] = []
  const predictedReturn: number[] = []
  const actualReturn: number[] = []
  const learnedRun = swingUp(model, horizon, seed, (state, plan) => {
    const c = comparePlan(model, state, plan)
    imagined.push(c.imagined)
    actual.push(c.actual)
    predictedReturn.push(c.predicted)
    actualReturn.push(c.obtained)
    progress(0.6 + (0.4 * imagined.length) / STEPS)
  })
  progress(1)
  return {
    input: inp,
    k: Array.from({ length: STEPS + 1 }, (_, i) => i),
    exact: exactRun.angle,
    learned: learnedRun.angle,
    exactTorque: exactRun.torque,
    learnedTorque: learnedRun.torque,
    exactReturn: exactRun.ret,
    learnedReturn: learnedRun.ret,
    imagined,
    actual,
    predictedReturn,
    actualReturn,
    loss,
  }
}
