/**
 * The offline gridworld of the implicit Q-learning figure. A bridge between two rows of traps leads straight to the
 * goal in 8 steps; a detour round the top takes 14. A dataset is collected (omai `collectDataset`) by a behaviour
 * policy that takes the optimal action with probability q and a uniformly random one otherwise, so it often falls off
 * the bridge. Three offline learners read the same dataset: behavioural cloning, naive offline value iteration (which
 * must assign values to actions the data never tried) and tabular implicit Q-learning, the engine's
 * `tabularBehaviourCloning`, `empiricalMdp` with `valueIteration`, and `tabularIql`.
 */
import {
  collectDataset,
  empiricalMdp,
  tabularBehaviourCloning,
  tabularIql,
  type TransitionDataset,
} from 'omai-engine/agents'
import { makeGridWorld } from 'omai-engine/environments'
import { Generator, keyFromPath } from 'omai-engine/random'
import { mdpFromEnv, timeLimit, valueIteration } from 'omai-engine/rl'

export const BRIDGE = ['.........', '.#######.', '.#XXXXX#.', 'S.......G', '##XXXXX##']
const WIDTH = 9
export const N_STATES = 45
const N_ACTIONS = 4
const SHAPE = { nStates: N_STATES, nActions: N_ACTIONS }
export const START = 27
export const GOAL = 35
/** Every step pays −1 (the step into the goal too); a trap pays −50 and ends the episode. */
const STEP = -1
const TRAP = -50
export const HORIZON = 40
export const GAMMA = 0.95
/** The return of the optimal policy (the 8-step bridge) and of the safe 14-step detour. */
export const OPTIMAL_RETURN = -8
export const DETOUR_RETURN = -14
/** Inverse temperature of the advantage weighting in policy extraction. */
export const BETA = 10
/** Expectile backups per IQL fit. */
const IQL_ITERATIONS = 80

const BASE = makeGridWorld({ map: BRIDGE, stepReward: STEP, goalReward: STEP, pitReward: TRAP, slip: 0 })
const ENV = timeLimit(BASE, HORIZON)
const TRUE_MDP = mdpFromEnv(BASE, GAMMA)
/** The optimal action of every cell (omai `valueIteration` on the true model). */
const OPTIMAL = valueIteration(TRUE_MDP).policy as readonly number[]

const MOVES = [-WIDTH, 1, WIDTH, -1]
const TRAPS = new Set(BRIDGE.flatMap((row, r) => [...row].flatMap((ch, c) => (ch === 'X' ? [r * WIDTH + c] : []))))
const WALLS = new Set(BRIDGE.flatMap((row, r) => [...row].flatMap((ch, c) => (ch === '#' ? [r * WIDTH + c] : []))))

/** The deterministic move of the bridge world (walls and edges block). */
function move(s: number, a: number): number {
  const r = Math.floor(s / WIDTH)
  const c = s % WIDTH
  if ((a === 1 && c === WIDTH - 1) || (a === 3 && c === 0)) return s
  const to = s + (MOVES[a] ?? 0)
  if (to < 0 || to >= N_STATES || WALLS.has(to)) return s
  return Math.floor(to / WIDTH) === r || a === 0 || a === 2 ? to : s
}

/** The undiscounted return of a deterministic policy from the start, and its path (at most HORIZON steps). */
export function rollout(policy: readonly number[]): { ret: number; path: number[] } {
  let s = START
  let ret = 0
  const path = [s]
  for (let t = 0; t < HORIZON; t++) {
    s = move(s, policy[s] ?? 0)
    path.push(s)
    if (TRAPS.has(s)) return { ret: ret + TRAP, path }
    ret += STEP
    if (s === GOAL) break
  }
  return { ret, path }
}

/** The dataset's transitions, its state-visit counts and the behaviour policy's mean return over its episodes. */
export interface Collected {
  readonly data: TransitionDataset<number, number>
  readonly visits: number[]
  readonly behaviour: number
}

/** Collect N episodes with the q-optimal behaviour policy. */
export function collect(q: number, episodes: number, seed: number): Collected {
  const behaviour = (s: number, k: ReturnType<typeof keyFromPath>) => {
    const [u = 0, v = 0] = new Generator(k).uniform([2]).data
    return u < q ? (OPTIMAL[s] ?? 0) : Math.min(N_ACTIONS - 1, Math.floor(v * N_ACTIONS))
  }
  const data = collectDataset(ENV, behaviour, { episodes, key: keyFromPath(seed, 7) })
  const visits = new Array<number>(N_STATES).fill(0)
  let total = 0
  for (const t of data) {
    visits[t.observation] += 1
    total += t.reward
  }
  return { data, visits, behaviour: total / episodes }
}

/**
 * Naive offline dynamic programming: omai `valueIteration` on the empirical model (`empiricalMdp`), where a pair the
 * data never tried still needs an outcome. Here it ends the episode with reward 0, a value no worse than the default
 * initial estimate of 0 that a Q-network would give it, and better than any real path to the goal.
 */
export function naiveOffline(data: TransitionDataset<number, number>): number[] {
  const mdp = empiricalMdp(data, { ...SHAPE, gamma: GAMMA, unseen: 'terminate' })
  return Array.from(valueIteration(mdp).policy as readonly number[])
}

export interface OfflineStudy {
  readonly taus: number[]
  /** Mean return over the datasets of tabular IQL at each τ, of BC and of naive offline value iteration. */
  readonly iql: number[]
  readonly bc: number
  readonly naive: number
  /** The behaviour policy's mean return in the data. */
  readonly behaviour: number
  /** The first dataset's IQL policy at each τ, its path, and the first dataset's state-visit counts. */
  readonly policies: number[][]
  readonly paths: number[][]
  readonly visits: number[]
}

/** IQL at each τ, BC and naive offline value iteration, each averaged over `datasets` datasets of N episodes. */
export function offlineStudy(
  q: number,
  episodes: number,
  datasets: number,
  seed: number,
  taus: number[],
): OfflineStudy {
  const iql = taus.map(() => 0)
  let bc = 0
  let naive = 0
  let behaviour = 0
  let policies: number[][] = []
  let paths: number[][] = []
  let visits: number[] = []
  for (let d = 0; d < datasets; d++) {
    const c = collect(q, episodes, seed * 1000 + d)
    const runs = taus.map(
      (tau) => tabularIql(c.data, { ...SHAPE, gamma: GAMMA, tau, beta: BETA, iterations: IQL_ITERATIONS }).policy,
    )
    runs.forEach((p, i) => {
      iql[i]! += rollout(p).ret / datasets
    })
    bc += rollout(tabularBehaviourCloning(c.data, SHAPE)).ret / datasets
    naive += rollout(naiveOffline(c.data)).ret / datasets
    behaviour += c.behaviour / datasets
    if (d === 0) {
      policies = runs
      paths = runs.map((p) => rollout(p).path)
      visits = c.visits
    }
  }
  return { taus, iql, bc, naive, behaviour, policies, paths, visits }
}
