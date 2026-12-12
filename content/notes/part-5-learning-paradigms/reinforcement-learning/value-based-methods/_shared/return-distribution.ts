/**
 * Tabular distributional policy evaluation on the ledge walk, for the distributional RL figure: the environment (omai
 * `tabularEnv`), its exact return distributions (omai `exactReturnDistribution`), and the two learners of the return
 * distribution of every state-action pair, omai `quantileTd` and `categoricalTd`, run on the walk's episodes.
 *
 * The ledge walk: from the start S the agent takes the ledge (action 0, 3 steps) or the detour (action 1, 7 steps) to
 * the goal. Every step pays -1 and the step into the goal pays 9 (a goal reward of 10 less the step). Each ledge step
 * slips with probability p, which ends the episode with reward -10. Discount 1.
 */
import {
  categoricalTd,
  type DistributionalTdState,
  exactReturnDistribution,
  quantileTd,
  type ReturnDistribution,
} from 'omai-engine/agents'
import { foldIn, type Key, keyFromPath } from 'omai-engine/random'
import { type Env, tabularEnv } from 'omai-engine/rl'
import { scene } from 'omai-engine/scene'

export const LEDGE_STEPS = 3
export const DETOUR_STEPS = 7
export const STEP_REWARD = -1
export const GOAL_REWARD = 10
export const FALL_REWARD = -10
export const LEDGE = 0
export const DETOUR = 1

const START = 0
/** Ledge cells after the start: 1 … LEDGE_STEPS - 1; detour cells: then DETOUR_STEPS - 1 of them; then goal and fall. */
const ledgeCell = (i: number) => i
const detourCell = (i: number) => LEDGE_STEPS - 1 + i
const GOAL = LEDGE_STEPS + DETOUR_STEPS - 1
const FALLEN = GOAL + 1
const N_STATES = FALLEN + 1
const N_ACTIONS = 2

/** The cell after one more step along a route, or the goal. */
function nextOn(route: 'ledge' | 'detour', stepsTaken: number): number {
  const length = route === 'ledge' ? LEDGE_STEPS : DETOUR_STEPS
  if (stepsTaken + 1 >= length) return GOAL
  return route === 'ledge' ? ledgeCell(stepsTaken + 1) : detourCell(stepsTaken + 1)
}

/** Which route a state is on and how many steps of it are behind the agent. */
function position(state: number): { route: 'ledge' | 'detour'; taken: number } | undefined {
  if (state >= 1 && state < LEDGE_STEPS) return { route: 'ledge', taken: state }
  if (state >= LEDGE_STEPS && state < GOAL) return { route: 'detour', taken: state - LEDGE_STEPS + 1 }
  return undefined
}

/** The ledge walk with slip probability p, as an omai environment (its model is the exact table). */
export function ledgeWalk(p: number): Env<number, number, number> {
  const step = (route: 'ledge' | 'detour', taken: number) => {
    const next = nextOn(route, taken)
    const reward = next === GOAL ? STEP_REWARD + GOAL_REWARD : STEP_REWARD
    const move = { probability: 1, state: next, reward, terminated: next === GOAL }
    if (route === 'detour' || p <= 0) return [move]
    return [
      { ...move, probability: 1 - p },
      { probability: p, state: FALLEN, reward: FALL_REWARD, terminated: true },
    ]
  }
  return tabularEnv({
    id: 'LedgeWalk-v0',
    description: 'A short ledge where every step may slip, or a longer safe detour, to a goal.',
    nStates: N_STATES,
    nActions: N_ACTIONS,
    initial: Array.from({ length: N_STATES }, (_, s) => (s === START ? 1 : 0)),
    render: () => scene(1, 1, []),
    transitions: (s, a) => {
      if (s === START) return step(a === LEDGE ? 'ledge' : 'detour', 0)
      const at = position(s)
      if (at === undefined) return [{ probability: 1, state: s, reward: 0, terminated: true }]
      return step(at.route, at.taken)
    },
  })
}

/** A discrete distribution: values (increasing) and their probabilities. */
export interface Discrete {
  readonly values: readonly number[]
  readonly probabilities: readonly number[]
}

/**
 * The policy whose returns are learned: the ledge or the detour with equal probability at the start, then walk on
 * (action 0; both actions walk on after the start).
 */
const walkPolicy = (state: number): readonly number[] => (state === START ? [0.5, 0.5] : [1, 0])

/** The exact return distribution of each action at the start. */
export function exactReturns(p: number): Record<'ledge' | 'detour', ReturnDistribution> {
  const z = exactReturnDistribution(ledgeWalk(p), walkPolicy)[START] ?? []
  const [ledge, detour] = [z[LEDGE], z[DETOUR]]
  if (ledge === undefined || detour === undefined) throw new Error('exactReturns: the start has two actions')
  return { ledge, detour }
}

export const meanOf = (d: Discrete) => d.values.reduce((s, v, i) => s + v * (d.probabilities[i] ?? 0), 0)

/** The support of the categorical learner: wide enough for every return of the walk. */
export const V_MIN = -15
export const V_MAX = 10

export type Representation = 'quantile' | 'categorical'

export interface TraceOptions {
  readonly representation: Representation
  /** Quantiles or atoms. */
  readonly size: number
  readonly slip: number
  readonly alpha: number
  readonly episodes: number
  readonly seed: number
  /** Keep a snapshot after every this many episodes (default 1). */
  readonly every?: number
}

/** The learnt distribution of each start action after every `every` episodes (index 0 is before learning). */
export interface ReturnTrace {
  readonly options: TraceOptions
  /** The episode count of each snapshot. */
  readonly episodes: number[]
  /** Quantile values (sorted) or atom probabilities, per episode, for the ledge and the detour. */
  readonly ledge: number[][]
  readonly detour: number[][]
  /** The atoms of the categorical learner (empty for quantiles). */
  readonly support: number[]
}

/** The midpoints of N equal probability bins, (2i - 1) / 2N, which quantile TD estimates. */
export const quantileLevels = (n: number) => Array.from({ length: n }, (_, i) => (2 * i + 1) / (2 * n))

/**
 * Learn the return distributions of the walk's state-action pairs from episodes that pick the ledge or the detour with
 * equal probability at the start and then walk on. Returns the start actions' distributions after every episode.
 */
export function learnReturns(options: TraceOptions): ReturnTrace {
  const { representation, size, slip, alpha, episodes, seed } = options
  const env = ledgeWalk(slip)
  const agent =
    representation === 'quantile'
      ? quantileTd(env, { levels: size, alpha, gamma: 1, policy: walkPolicy })
      : categoricalTd(env, { atoms: size, vMin: V_MIN, vMax: V_MAX, alpha, gamma: 1, policy: walkPolicy })
  const runKey: Key = keyFromPath(seed, 0)
  let learner: DistributionalTdState = agent.init(runKey)
  const support = representation === 'categorical' ? [...learner.grid] : []
  const snapshot = (a: number) => {
    const i = START * learner.nActions + a
    const row = Array.from(learner.theta.subarray(i * size, (i + 1) * size))
    return representation === 'quantile' ? row.sort((x, y) => x - y) : row
  }
  const every = Math.max(1, Math.round(options.every ?? 1))
  const ledge = [snapshot(LEDGE)]
  const detour = [snapshot(DETOUR)]
  const counts = [0]
  for (let e = 0; e < episodes; e++) {
    const ek = foldIn(runKey, e)
    let state = env.reset(foldIn(ek, 0)).state
    // The walk ends within DETOUR_STEPS steps; the bound guards the loop.
    for (let t = 0; t < DETOUR_STEPS + 1; t++) {
      const k = foldIn(ek, t + 1)
      const action = agent.act(learner, state, k)
      const o = env.step(state, action, foldIn(k, 1))
      learner = agent.learn(
        learner,
        {
          observation: state,
          action,
          reward: o.reward,
          nextObservation: o.state,
          terminated: o.terminated,
          truncated: false,
        },
        foldIn(k, 2),
      )
      if (o.terminated) break
      state = o.state
    }
    if ((e + 1) % every === 0 || e + 1 === episodes) {
      ledge.push(snapshot(LEDGE))
      detour.push(snapshot(DETOUR))
      counts.push(e + 1)
    }
  }
  return { options, episodes: counts, ledge, detour, support }
}

/** The cumulative distribution function as a step line: x and y arrays from `lo` to `hi`. */
export function cdfSteps(values: readonly number[], probabilities: readonly number[], lo: number, hi: number) {
  const order = values.map((v, i) => [v, probabilities[i] ?? 0] as const).sort((a, b) => a[0] - b[0])
  const x: number[] = [lo]
  const y: number[] = [0]
  let c = 0
  for (const [v, pr] of order) {
    if (pr <= 0) continue
    x.push(v, v)
    y.push(c, c + pr)
    c += pr
  }
  x.push(hi)
  y.push(c)
  return { x, y }
}

/** A learnt distribution as values and probabilities: N quantiles at 1/N each, or atoms with their probabilities. */
export function asDiscrete(row: readonly number[], support: readonly number[]): Discrete {
  if (support.length === 0) return { values: row.slice(), probabilities: row.map(() => 1 / row.length) }
  return { values: support.slice(), probabilities: row.slice() }
}
