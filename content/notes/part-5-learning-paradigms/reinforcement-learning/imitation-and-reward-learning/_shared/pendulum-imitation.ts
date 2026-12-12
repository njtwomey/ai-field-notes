/**
 * Imitation on Pendulum-v1 (omai `pendulum`, gymnasium's swing-up task) for the behavioural-cloning and DAgger notes.
 *
 * The expert is a hand-built controller: energy pumping swings the pendulum up (the torque `k (E* - E) omega` raises
 * the energy `E = omega^2 / 6 + 5 cos(theta)` towards its upright value `E* = 5`, since `dE/dt = u omega`), and an
 * LQR gain (omai `control.dlqr` on the dynamics linearised at the top, with the task's own cost weights) balances
 * it once the pole is within 0.6 rad of upright. The learner is omai's DAgger learner (`daggerAlgorithm`, an MLP
 * regressor trained by Adam on squared error, run as a policy by `daggerPolicy`). Behavioural cloning is DAgger with `beta = 1` at every iteration (every
 * episode follows the expert), so both methods train the same network on the same number of labels.
 */
import { daggerAlgorithm, daggerPolicy } from 'omai-engine/agents'
import { angleNormalize, pendulum, type PendulumState } from 'omai-engine/environments'
import { control } from 'omai-engine/dynamics'
import { key, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** Start angles and angular velocities of the grid of episodes drawn in the behavioural-cloning figure. */
export const GRID_THETA = Array.from({ length: 13 }, (_, i) => -Math.PI + (i * Math.PI) / 6)
export const GRID_OMEGA = [-3, -2, -1, 0, 1, 2, 3]

/** Steps per episode (10 s at the task's 0.05 s step). */
export const HORIZON = 200
const DT = 0.05
const G = 10
const MAX_TORQUE = 2
/** Energy-pumping gain of the expert. */
const PUMP = 1
/** The expert balances with LQR within this angle of upright. */
const BALANCE_ANGLE = 0.6

const clip = (u: number) => Math.min(MAX_TORQUE, Math.max(-MAX_TORQUE, u))

/** The LQR gain on (theta, omega) of the upright pendulum, linearised: theta' = theta + dt omega', omega' = omega + dt (15 theta + 3 u). */
const GAIN = (() => {
  const a = [
    [1 + 1.5 * G * DT * DT, DT],
    [1.5 * G * DT, 1],
  ]
  const b = [[3 * DT * DT], [3 * DT]]
  const k = toFlat(
    control.dlqr(
      a,
      b,
      [
        [1, 0],
        [0, 0.1],
      ],
      [[0.001]],
    ).K,
  )
  return [k[0] ?? 0, k[1] ?? 0] as const
})()

/** The expert's torque at angle theta (0 upright) and angular velocity omega. */
export function expertTorque(theta: number, omega: number): number {
  const th = angleNormalize(theta)
  if (Math.cos(th) > Math.cos(BALANCE_ANGLE) && Math.abs(omega) < 4) return clip(-(GAIN[0] * th + GAIN[1] * omega))
  const energy = (omega * omega) / 6 + 5 * Math.cos(th)
  // At rest the pump has no velocity to work with; push in the positive direction.
  return clip(PUMP * (5 - energy) * (omega === 0 ? 1 : omega))
}

/** The expert as a policy on Pendulum-v1's observation [cos theta, sin theta, omega]. */
export const expertPolicy = (o: readonly number[]): number[] => [
  expertTorque(Math.atan2(o[1] ?? 0, o[0] ?? 1), o[2] ?? 0),
]

const ENV = pendulum.create()
/** Pendulum-v1 with this study's horizon. */
const TASK = { ...ENV, spec: { ...ENV.spec, maxEpisodeSteps: HORIZON } }

/** One episode from a start: the angle (wrapped into [-pi, pi)), the angular velocity and the cost of each step. */
export type Path = { readonly theta: number[]; readonly omega: number[]; readonly cost: number[] }

/** An episode of a policy on observations from `start` (Pendulum-v1 is deterministic). */
export function rollout(policy: (o: readonly number[]) => readonly number[], start: PendulumState): Path {
  let state = start
  let obs = ENV.observe?.(start) ?? [Math.cos(start[0]), Math.sin(start[0]), start[1]]
  const theta = [angleNormalize(start[0])]
  const omega = [start[1]]
  const cost: number[] = []
  for (let t = 0; t < HORIZON; t++) {
    const step = ENV.step(state, policy(obs), key(0))
    cost.push(-step.reward)
    state = step.state
    obs = step.observation
    theta.push(angleNormalize(state[0]))
    omega.push(state[1])
  }
  return { theta, omega, cost }
}

/** Whether a path ends balanced: within 0.3 rad of upright for its last 20 steps. */
export const upright = (p: Path) => p.theta.slice(-20).every((th) => Math.abs(th) < 0.3)

/** The test starts: Pendulum-v1's own reset (theta uniform in [-pi, pi), omega uniform in [-1, 1]), seeded. */
export function testStarts(n: number): PendulumState[] {
  return Array.from({ length: n }, (_, i) => ENV.reset(keyFromPath(7, i)).state)
}

export type ImitationMethod = 'bc' | 'dagger'

export type ImitationInput = {
  readonly method: ImitationMethod
  /** Rounds of collecting, labelling and retraining. */
  readonly iterations: number
  /** Episodes collected per round. */
  readonly episodes: number
  /** Adam minibatch steps per round. */
  readonly steps: number
  readonly learningRate: number
  readonly hidden: number
  readonly seed: number
  /** Test starts per evaluation. */
  readonly tests: number
}

/** One round: labels so far, the learner's mean squared error on all of them, the learner's mean episode cost and upright share on the test starts, and the states collected in the round. */
export type Round = {
  readonly labels: number
  readonly mse: number
  readonly cost: number
  readonly upright: number
  readonly theta: number[]
  readonly omega: number[]
}

/** Run behavioural cloning or DAgger; `onRound` sees each round's learner (for extra evaluations). */
export function runImitation(
  input: ImitationInput,
  onRound?: (policy: (o: readonly number[]) => readonly number[], round: number) => void,
  progress?: (fraction: number) => void,
): Round[] {
  const beta = input.method === 'bc' ? () => 1 : (i: number) => (i === 0 ? 1 : 0)
  const algorithm = daggerAlgorithm(TASK, expertPolicy, {
    episodesPerIteration: input.episodes,
    beta,
    hidden: [input.hidden],
    epochs: input.steps,
    learningRate: input.learningRate,
    maxEpisodeSteps: HORIZON,
    key: keyFromPath(input.seed, 1),
  })
  const starts = testStarts(input.tests)
  const rounds: Round[] = []
  let seen = 0
  for (const { state } of iterate(algorithm, { seed: input.seed, maxSteps: input.iterations + 1 })) {
    if (state.iteration === 0) continue
    const act = daggerPolicy(state, TASK)
    // The learner is deterministic, so the key is never read.
    const policy = (o: readonly number[]) => act(o, key(0))
    const paths = starts.map((s) => rollout(policy, s))
    const fresh = state.dataset.slice(seen)
    seen = state.dataset.length
    rounds.push({
      labels: state.dataset.length,
      mse: -state.agreement,
      cost: paths.reduce((a, p) => a + p.cost.reduce((x, y) => x + y, 0), 0) / paths.length,
      upright: paths.filter(upright).length / paths.length,
      theta: fresh.map((d) => Math.atan2(d.observation[1] ?? 0, d.observation[0] ?? 1)),
      omega: fresh.map((d) => d.observation[2] ?? 0),
    })
    onRound?.(policy, rounds.length)
    progress?.(rounds.length / input.iterations)
    if (rounds.length >= input.iterations) break
  }
  return rounds
}

/** The mean cumulative cost after each step over the test starts, for a policy. */
export function cumulativeCost(policy: (o: readonly number[]) => readonly number[], starts: readonly PendulumState[]) {
  const total = new Array<number>(HORIZON).fill(0)
  for (const s of starts) {
    let run = 0
    rollout(policy, s).cost.forEach((c, t) => {
      run += c
      total[t] += run / starts.length
    })
  }
  return total
}
