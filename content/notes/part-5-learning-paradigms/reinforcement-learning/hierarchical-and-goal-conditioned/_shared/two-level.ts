/**
 * A two-level agent on a nine-room maze, against flat Q-learning. The agent is omai's `twoLevelAgent`: the high level
 * picks a subgoal (a doorway or a room centre) every k steps, or sooner when the subgoal is reached, and learns its
 * subgoal values by SMDP Q-learning: Q(s, g) moves towards the discounted reward collected while pursuing g plus
 * gamma^tau max Q(s', .). The low level drives towards the subgoal, either with a policy solved in advance from the maze
 * model (`low: 'model'`, a pretrained skill) or with a goal-conditioned Q-table learnt at the same time from the
 * intrinsic reward -1 per step until the subgoal is reached; every low-level move updates the table for all subgoals
 * (hindsight relabelling in its tabular form). Both are trained with `trainAgent`, as is the flat baseline, omai
 * `qLearning`, on the same maze.
 */
import { qLearning, twoLevelAgent } from 'omai-engine/agents'
import { keyFromPath } from 'omai-engine/random'
import { type Env, tabularEnv, timeLimit, trainAgent } from 'omai-engine/rl'
import { scene } from 'omai-engine/scene'
import { fromAscii, shortestPath } from 'omai-engine/worlds'
import { gridLayout } from './layout'

/** Nine 5 x 5 rooms; ten doorways join them. `w` is a wall. */
export const NINE_ROOMS: readonly string[] = [
  'wwwwwwwwwwwwwwwwwww',
  'w     w     w     w',
  'w           w     w',
  'w     w     w     w',
  'w     w           w',
  'w     w     w     w',
  'ww wwwwww wwwwwwwww',
  'w     w     w     w',
  'w     w           w',
  'w     w     w     w',
  'w           w     w',
  'w     w     w     w',
  'wwww wwwwwwwwwww ww',
  'w     w     w     w',
  'w     w     w     w',
  'w           w     w',
  'w     w           w',
  'w     w     w     w',
  'wwwwwwwwwwwwwwwwwww',
]
export const MAZE = gridLayout(NINE_ROOMS)
/** Bottom-left corner of the bottom-left room. */
export const START = MAZE.cellAt(17, 1)
/** Top-right corner of the top-right room. */
export const GOAL = MAZE.cellAt(1, 17)
/** Candidate subgoals: the ten doorways, the nine room centres and the goal. */
export const SUBGOALS: readonly number[] = [
  ...[
    [15, 6],
    [16, 12],
    [12, 16],
    [8, 12],
    [10, 6],
    [6, 2],
    [2, 6],
    [4, 12],
    [12, 4],
    [6, 9],
  ].map(([r, c]) => MAZE.cellAt(r, c)),
  ...[3, 9, 15].flatMap((r) => [3, 9, 15].map((c) => MAZE.cellAt(r, c))),
  GOAL,
]
/** Moves on the shortest route from START to GOAL (omai `shortestPath` on the same map). */
export const SHORTEST =
  (shortestPath(fromAscii(NINE_ROOMS, { legend: { w: { terrain: 'wall' } } }), 17 * MAZE.width + 1, MAZE.width + 17)
    ?.length ?? 1) - 1
export const GAMMA = 0.99
export const ALPHA = 0.5
export const EPSILON = 0.1
/** Steps before an episode is cut off. */
export const MAX_STEPS = 400

const ROW_COL_MOVES: readonly (readonly [number, number])[] = [
  [-1, 0],
  [0, 1],
  [1, 0],
  [0, -1],
]

/** The cell reached from `s` by move `a`; walls block. */
export function move(s: number, a: number): number {
  const [r, c] = MAZE.cells[s] ?? [0, 0]
  const [dr, dc] = ROW_COL_MOVES[a] ?? [0, 0]
  const next = MAZE.cellAt(r + dr, c + dc)
  return next >= 0 ? next : s
}

/** The maze as an omai environment: deterministic moves, reward 1 for reaching the goal, which ends the episode. */
export function mazeEnv(): Env<number, number, number> {
  const n = MAZE.cells.length
  return tabularEnv({
    id: 'NineRooms-v0',
    description: 'nine rooms joined by ten doorways; reach the top-right corner',
    nStates: n,
    nActions: 4,
    initial: Array.from({ length: n }, (_, s) => (s === START ? 1 : 0)),
    transitions: (s, a) => {
      const next = move(s, a)
      return [{ probability: 1, state: next, reward: next === GOAL ? 1 : 0, terminated: next === GOAL }]
    },
    render: () => scene(1, 1, []),
  })
}

export type LowLevel = 'pretrained' | 'learnt'

export type TwoLevelInput = {
  readonly horizon: number
  readonly episodes: number
  readonly runs: number
  readonly seed: number
}

export type TwoLevelRun = {
  /** Steps per training episode. */
  readonly steps: number[]
  /** The greedy rollout after training: cells visited and the subgoals chosen, in order. */
  readonly path: number[]
  readonly subgoals: number[]
}

export type TwoLevelStudy = {
  readonly flat: number[]
  readonly pretrained: number[]
  readonly learnt: number[]
  /** Greedy rollouts after the first run's training. */
  readonly rollout: Record<LowLevel, TwoLevelRun>
}

/** One training run of the two-level agent (omai `twoLevelAgent`); returns steps per episode and the greedy rollout. */
export function trainTwoLevel(low: LowLevel, horizon: number, episodes: number, seed: number) {
  const env = timeLimit(mazeEnv(), MAX_STEPS)
  const agent = twoLevelAgent(env, {
    subgoals: SUBGOALS,
    horizon,
    low: low === 'pretrained' ? 'model' : 'learnt',
    model: mazeEnv().model,
    gamma: GAMMA,
    alpha: ALPHA,
    epsilon: EPSILON,
  })
  const result = trainAgent(env, agent, { episodes, seed, checkpoints: false })
  // The greedy rollout runs on the bare maze; `maxSteps` bounds it as the time limit did.
  const greedy = agent.rollout(result.agent, mazeEnv(), { maxSteps: MAX_STEPS, key: keyFromPath(seed, 3) })
  return { steps: [...result.lengths], path: greedy.path, subgoals: greedy.chosen }
}

/** Flat tabular Q-learning (omai `qLearning`) on the same maze: steps per episode. */
export function trainFlat(episodes: number, seed: number): number[] {
  const env = timeLimit(mazeEnv(), MAX_STEPS)
  const result = trainAgent(env, qLearning(env, { alpha: ALPHA, gamma: GAMMA, epsilon: EPSILON }), {
    episodes,
    seed,
    checkpoints: false,
  })
  return [...result.lengths]
}

const meanOf = (runs: readonly (readonly number[])[]): number[] =>
  (runs[0] ?? []).map((_, e) => runs.reduce((acc, r) => acc + (r[e] ?? MAX_STEPS), 0) / runs.length)

/** Flat, two-level with pretrained skills and two-level with skills learnt alongside, `runs` runs each. */
export function twoLevelStudy(input: TwoLevelInput, progress: (fraction: number) => void = () => {}): TwoLevelStudy {
  const total = 3 * input.runs
  let done = 0
  const tick = () => progress(++done / total)
  const flat = Array.from({ length: input.runs }, (_, r) => {
    const out = trainFlat(input.episodes, input.seed * 100 + r)
    tick()
    return out
  })
  const runsOf = (low: LowLevel) =>
    Array.from({ length: input.runs }, (_, r) => {
      const out = trainTwoLevel(low, input.horizon, input.episodes, input.seed * 100 + r)
      tick()
      return out
    })
  const pre = runsOf('pretrained')
  const learnt = runsOf('learnt')
  const first = (runs: ReturnType<typeof runsOf>): TwoLevelRun => {
    const r = runs[0]
    return { steps: r?.steps ?? [], path: r?.path ?? [], subgoals: r?.subgoals ?? [] }
  }
  return {
    flat: meanOf(flat),
    pretrained: meanOf(pre.map((r) => r.steps)),
    learnt: meanOf(learnt.map((r) => r.steps)),
    rollout: { pretrained: first(pre), learnt: first(learnt) },
  }
}
