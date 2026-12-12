/**
 * A two-level agent on a nine-room maze, against flat Q-learning. The high level picks a subgoal (a doorway or a room
 * centre) every k steps, or sooner when the subgoal is reached, and learns its subgoal values by SMDP Q-learning:
 * Q(s, g) moves towards the discounted reward collected while pursuing g plus gamma^tau max Q(s', .). The low level
 * drives towards the subgoal, either with a policy solved in advance from the maze model (omai `subgoalOption`, a
 * pretrained skill) or with a goal-conditioned Q-table learnt at the same time from the intrinsic reward -1 per step
 * until the subgoal is reached; every low-level move updates the table for all subgoals (hindsight relabelling in its
 * tabular form). The flat baseline is omai `qLearning` with `trainAgent` on the same maze.
 *
 * Stands in for omai's missing `twoLevelAgent` (OMAI_ENGINE_GAPS.md, hierarchical-and-goal-conditioned-1).
 */
import { qLearning, subgoalOption } from 'omai-engine/agents'
import { Generator, keyFromPath } from 'omai-engine/random'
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

/** Pretrained skills: for each subgoal, the move per cell of a policy solved from the maze model. */
export function pretrainedSkills(): number[][] {
  const model = mazeEnv().model
  if (model === undefined) throw new Error('the maze environment has no model')
  const all = MAZE.cells.map((_, s) => s)
  return SUBGOALS.map((g) => {
    const option = subgoalOption(model, all, g, { gamma: 0.95 })
    return all.map((s) => {
      const p = option.policy(s)
      let best = 0
      for (let a = 1; a < p.length; a++) if ((p[a] ?? 0) > (p[best] ?? 0)) best = a
      return best
    })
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

/** A stream of uniform numbers drawn in blocks from an omai Generator. */
function uniforms(key: ReturnType<typeof keyFromPath>) {
  const gen = new Generator(key)
  let block = gen.uniform([4096]).data
  let i = 0
  return (): number => {
    if (i >= block.length) {
      block = gen.uniform([4096]).data
      i = 0
    }
    return block[i++] ?? 0
  }
}

function argmaxRow(q: Float64Array, offset: number, n: number, u: () => number): number {
  let best = -Infinity
  let choice = 0
  let ties = 0
  for (let j = 0; j < n; j++) {
    const v = q[offset + j] ?? 0
    if (v > best) {
      best = v
      choice = j
      ties = 1
    } else if (v === best) {
      ties += 1
      if (u() * ties < 1) choice = j
    }
  }
  return choice
}

function maxRow(q: Float64Array, offset: number, n: number): number {
  let m = -Infinity
  for (let j = 0; j < n; j++) m = Math.max(m, q[offset + j] ?? 0)
  return m
}

/** One training run of the two-level agent; returns steps per episode and the greedy rollout afterwards. */
export function trainTwoLevel(low: LowLevel, horizon: number, episodes: number, seed: number, skills: number[][]) {
  const nS = MAZE.cells.length
  const nG = SUBGOALS.length
  const qHigh = new Float64Array(nS * nG)
  // Low-level values start at 0, above every true value (-1 per step), so untried moves look best: optimism explores.
  const qLow = new Float64Array(nS * nG * 4)
  const u = uniforms(keyFromPath(seed, low === 'pretrained' ? 1 : 2))
  const lowAct = (s: number, gi: number, explore: boolean): number => {
    if (low === 'pretrained') return skills[gi]?.[s] ?? 0
    if (explore && u() < EPSILON) return Math.min(3, Math.floor(u() * 4))
    return argmaxRow(qLow, (s * nG + gi) * 4, 4, u)
  }
  const episode = (learn: boolean) => {
    let s = START
    let t = 0
    const path = [s]
    const chosen: number[] = []
    while (t < MAX_STEPS && s !== GOAL) {
      const gi = learn && u() < EPSILON ? Math.min(nG - 1, Math.floor(u() * nG)) : argmaxRow(qHigh, s * nG, nG, u)
      const goal = SUBGOALS[gi] ?? START
      chosen.push(goal)
      const s0 = s
      let reward = 0
      let discount = 1
      for (let tau = 0; tau < horizon && t < MAX_STEPS; tau++) {
        const a = lowAct(s, gi, learn)
        const next = move(s, a)
        if (learn && low === 'learnt') {
          // Hindsight for the low level: the move teaches every subgoal at once (all-goals updating), as if each had
          // been the one pursued; the subgoal reached pays 0 and ends, every other move costs 1.
          for (let h = 0; h < nG; h++) {
            const target = next === SUBGOALS[h] ? 0 : -1 + 0.95 * maxRow(qLow, (next * nG + h) * 4, 4)
            const i = (s * nG + h) * 4 + a
            qLow[i] = (qLow[i] ?? 0) + ALPHA * (target - (qLow[i] ?? 0))
          }
        }
        reward += discount * (next === GOAL ? 1 : 0)
        discount *= GAMMA
        s = next
        t += 1
        path.push(s)
        if (s === GOAL || s === goal) break
      }
      if (learn) {
        // SMDP Q-learning: the whole subgoal period is one transition of the high level.
        const i = s0 * nG + gi
        const target = reward + (s === GOAL ? 0 : discount * maxRow(qHigh, s * nG, nG))
        qHigh[i] = (qHigh[i] ?? 0) + ALPHA * (target - (qHigh[i] ?? 0))
      }
    }
    return { steps: t, path, chosen }
  }
  const steps: number[] = []
  for (let e = 0; e < episodes; e++) steps.push(episode(true).steps)
  const greedy = episode(false)
  return { steps, path: greedy.path, subgoals: greedy.chosen }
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
  const skills = pretrainedSkills()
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
      const out = trainTwoLevel(low, input.horizon, input.episodes, input.seed * 100 + r, skills)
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
