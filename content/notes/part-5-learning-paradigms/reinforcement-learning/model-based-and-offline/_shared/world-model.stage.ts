/**
 * The world-model figure's run, in the site's stage worker. A one-step dynamics model of the pendulum (omai
 * `pendulumDynamics`, gymnasium's Pendulum: angle θ, angular velocity ω, torque u in [−2, 2], 0.05 s per step) is a
 * tanh `mlp` from (cos θ, sin θ, ω / 8, u / 2) to the change (Δθ, Δω), fitted with `fit` and Adam to transitions
 * collected under random torques. Several such models with different seeds form an ensemble. Each is then rolled out
 * on its own predictions ("imagined") from held-out starts under held-out torque sequences, beside the true pendulum.
 */
import { xy } from 'omai-engine/data'
import { pendulumDynamics } from 'omai-engine/environments'
import { mse } from 'omai-engine/losses'
import { fit, mlp, Tanh, type Params } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { tensor, toFlat } from 'omai-engine/tensor'

const HIDDEN = [32, 32]
/** Steps per collected episode. */
const EPISODE = 50
/** Held-out starts, and the longest imagined rollout. */
const TESTS = 12
export const MAX_HORIZON = 60

export interface WorldModelInput {
  /** Transitions in the training data (episodes of 50 steps). */
  readonly transitions: number
  readonly steps: number
  readonly members: number
  readonly seed: number
}

export interface WorldModelResult {
  readonly input: WorldModelInput
  /** Steps 0 … MAX_HORIZON. */
  readonly k: number[]
  /** The angle of the first held-out rollout: the true pendulum and each member's imagination. */
  readonly truth: number[]
  readonly imagined: number[][]
  /** Mean absolute angle error (radians, wrapped) over held-out rollouts, per step, for each member. */
  readonly error: number[][]
  /** The final one-step training loss of each member. */
  readonly loss: number[]
}

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a))
const input = (th: number, om: number, u: number) => [Math.cos(th), Math.sin(th), om / 8, u / 2]

/** Episodes of random torques from random starts: rows of model input and the observed change of state. */
function collect(n: number, seed: number) {
  const x: number[][] = []
  const y: number[][] = []
  const g = new Generator(keyFromPath(seed, 1))
  for (let e = 0; x.length < n; e++) {
    const [a = 0, b = 0] = g.uniform([2]).data
    let th = (2 * a - 1) * Math.PI
    let om = 2 * b - 1
    const us = g.uniform([EPISODE]).data
    for (let t = 0; t < EPISODE && x.length < n; t++) {
      const u = 4 * (us[t] ?? 0.5) - 2
      const next = pendulumDynamics([th, om], u).state
      x.push(input(th, om, u))
      y.push([wrap((next[0] ?? 0) - th), (next[1] ?? 0) - om])
      th = next[0] ?? 0
      om = next[1] ?? 0
    }
  }
  return { x, y }
}

/** Held-out starts and torque sequences, the same for every member and every setting. */
function tests() {
  const g = new Generator(keyFromPath(999, 2))
  return Array.from({ length: TESTS }, () => {
    const [a = 0, b = 0] = g.uniform([2]).data
    const us = Array.from(g.uniform([MAX_HORIZON]).data, (v) => 4 * v - 2)
    return { th: (2 * a - 1) * Math.PI, om: 2 * b - 1, us }
  })
}

export function worldModelStudy(inp: WorldModelInput, progress: (fraction: number) => void): WorldModelResult {
  const { transitions, steps, members, seed } = inp
  const data = collect(transitions, seed)
  const set = xy(data.x, data.y)
  const cases = tests()
  const k = Array.from({ length: MAX_HORIZON + 1 }, (_, i) => i)
  const truths = cases.map((c) => {
    const th = [c.th]
    let s: readonly [number, number] = [c.th, c.om]
    for (const u of c.us) {
      s = pendulumDynamics(s, u).state
      th.push(s[0])
    }
    return th
  })
  const imagined: number[][] = []
  const error: number[][] = []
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
            progress(Math.min(0.99, (m + ctx.step / Math.max(1, steps)) / members)),
        },
      ],
    })
    loss.push(r.losses[r.losses.length - 1] ?? Number.NaN)
    const params = r.params as Params
    const err = new Array<number>(MAX_HORIZON + 1).fill(0)
    cases.forEach((c, i) => {
      let th = c.th
      let om = c.om
      const path = [th]
      for (const u of c.us) {
        const d = Array.from(toFlat(model.apply(params, tensor([input(th, om, u)]))))
        th += d[0] ?? 0
        om += d[1] ?? 0
        path.push(th)
      }
      path.forEach((v, t) => {
        err[t]! += Math.abs(wrap(v - (truths[i]?.[t] ?? 0))) / TESTS
      })
      if (i === 0) imagined.push(path)
    })
    error.push(err)
  }
  progress(1)
  return { input: inp, k, truth: truths[0] ?? [], imagined, error, loss }
}
