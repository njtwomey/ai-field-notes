/**
 * Reward shaping on a walled gridworld: Q-learning (omai `qLearning`, `trainAgent`) on the true reward (1 for reaching
 * the goal, 0 otherwise), on the true reward plus a potential-based shaping term F = gamma Phi(s') - Phi(s) with
 * Phi(s) = w gamma^(d(s) - 1) (the optimal value when d is the true distance and w = 1), and on the true reward plus a bonus w for every move that lowers d (not of potential form). d is
 * either the shortest-path distance to the goal (omai `distanceField`, a good heuristic) or the Manhattan distance,
 * which ignores the wall and so points into it. The potential term comes from omai's `potentialShaping` wrapper and the
 * bonus from `transformTransition`, both around the time-limited true-reward environment.
 */
import { qLearning, type TabularState } from 'omai-engine/agents'
import { potentialShaping, tabularEnv, timeLimit, trainAgent, transformTransition } from 'omai-engine/rl'
import { scene } from 'omai-engine/scene'
import { distanceField, fromAscii } from 'omai-engine/worlds'
import { MOVES } from './gridworld'

export const WIDTH = 7
export const HEIGHT = 5
export const START = 0
/** Bottom-right corner. */
export const GOAL = 6
/** The wall: x = 3 for y = 0 to 3; the only way through is the top row. */
export const WALL = [3, 10, 17, 24]
export const GAMMA = 0.95
export const MAX_STEPS = 100

export type Shaping = 'none' | 'potential' | 'bonus'
export type Heuristic = 'path' | 'manhattan'
export const SHAPINGS: readonly Shaping[] = ['none', 'potential', 'bonus']

export type ShapingInput = {
  readonly weight: number
  readonly heuristic: Heuristic
  readonly episodes: number
  readonly repeats: number
  readonly seed: number
}

export type ShapingRun = {
  /** Steps to the goal in each training episode (MAX_STEPS when it timed out). */
  readonly steps: number[]
  /** Greedy action per cell after training (-1 on the wall and the goal). */
  readonly greedy: number[]
  /** The greedy path from the start (at most 40 cells). */
  readonly path: number[]
}

export type ShapingStudy = Record<
  Shaping,
  { readonly mean: number[]; readonly first: ShapingRun; readonly reached: number }
>

const xy = (s: number): [number, number] => [s % WIDTH, Math.floor(s / WIDTH)]
/** The map, bottom row first, so that omai's cell index is y * WIDTH + x as here. */
const MAP = ['S..#..G', '...#...', '...#...', '...#...', '.......']
const PATH_DISTANCE = Array.from(distanceField(fromAscii(MAP), GOAL))

/** Distance to the goal: along the shortest path, or Manhattan (ignoring the wall). */
export function distanceTo(heuristic: Heuristic): number[] {
  if (heuristic === 'path') return PATH_DISTANCE.map((d) => (Number.isFinite(d) ? d : 0))
  const [gx, gy] = xy(GOAL)
  return Array.from({ length: WIDTH * HEIGHT }, (_, s) => Math.abs(xy(s)[0] - gx) + Math.abs(xy(s)[1] - gy))
}

/** The cell reached from `s` by move `a`; edges and the wall block. */
export function step(s: number, a: number): number {
  const [x, y] = xy(s)
  const [dx, dy] = MOVES[a]
  const nx = x + dx
  const ny = y + dy
  if (nx < 0 || ny < 0 || nx >= WIDTH || ny >= HEIGHT) return s
  const next = ny * WIDTH + nx
  return WALL.includes(next) ? s : next
}

/** The gridworld with its true reward: 1 on reaching the goal, 0 otherwise. */
function trueEnv() {
  const n = WIDTH * HEIGHT
  return timeLimit(
    tabularEnv({
      id: 'ShapedGrid-v0',
      description: 'a walled gridworld with a shaped reward',
      nStates: n,
      nActions: 4,
      initial: Array.from({ length: n }, (_, s) => (s === START ? 1 : 0)),
      transitions: (s, a) => {
        const next = step(s, a)
        return [{ probability: 1, state: next, reward: next === GOAL ? 1 : 0, terminated: next === GOAL }]
      },
      render: () => scene(1, 1, []),
    }),
    MAX_STEPS,
  )
}

/**
 * The environment with a shaped reward: the potential term gamma Phi(s') - Phi(s), with Phi = 0 at the goal so that an
 * episode's shaping terms telescope to -Phi(start), or the bonus w for every move that lowers d.
 */
export function shapedEnv(kind: Shaping, weight: number, heuristic: Heuristic) {
  const d = distanceTo(heuristic)
  const env = trueEnv()
  if (kind === 'potential') return potentialShaping(env, (s) => weight * GAMMA ** (d[s] - 1), { gamma: GAMMA })
  if (kind === 'bonus') return transformTransition(env, (s, _a, next, r) => r + (d[next] < d[s] ? weight : 0))
  return env
}

function greedyOf(q: Float64Array): number[] {
  return Array.from({ length: WIDTH * HEIGHT }, (_, s) => {
    if (s === GOAL || WALL.includes(s)) return -1
    let best = 0
    for (let a = 1; a < 4; a++) if (q[s * 4 + a] > q[s * 4 + best]) best = a
    return best
  })
}

function runOnce(kind: Shaping, input: ShapingInput, repeat: number): ShapingRun {
  const env = shapedEnv(kind, input.weight, input.heuristic)
  const result = trainAgent(env, qLearning(env, { alpha: 0.5, gamma: GAMMA, epsilon: 0.1 }), {
    episodes: input.episodes,
    seed: input.seed * 1000 + repeat,
    checkpoints: false,
  })
  const greedy = greedyOf((result.agent as TabularState).Q)
  const path = [START]
  while (path.length < 40 && path[path.length - 1] !== GOAL)
    path.push(step(path[path.length - 1], greedy[path[path.length - 1]]))
  return { steps: [...result.lengths], greedy, path }
}

/** Every shaping, `repeats` training runs each. */
export function shapingStudy(input: ShapingInput, progress: (fraction: number) => void = () => {}): ShapingStudy {
  const out = {} as Record<Shaping, ShapingStudy[Shaping]>
  SHAPINGS.forEach((kind, i) => {
    const runs = Array.from({ length: input.repeats }, (_, r) => runOnce(kind, input, r))
    out[kind] = {
      mean: runs[0].steps.map((_, e) => runs.reduce((acc, run) => acc + (run.steps[e] ?? MAX_STEPS), 0) / runs.length),
      first: runs[0],
      reached: runs.filter((run) => run.path[run.path.length - 1] === GOAL).length / runs.length,
    }
    progress((i + 1) / SHAPINGS.length)
  })
  return out
}
