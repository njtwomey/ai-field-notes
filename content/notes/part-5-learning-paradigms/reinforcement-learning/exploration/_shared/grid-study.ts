/**
 * Count-based exploration on an open grid with one distant goal (omai `makeGridWorld`: deterministic moves, reward 1
 * for entering the goal, which ends the episode, and 0 for every other step; episodes stop after T steps). Two learners
 * see the same episodes: ε-greedy Q-learning (omai `qLearning`), and the same learner trained on the task reward plus
 * the count bonus β / √N(s') of the cell it enters (omai `intrinsicReward` with `countBonusModule`). The study
 * reports the mean visits per cell, the share of runs that reach the goal in each episode and the share of cells seen.
 */
import { countBonusModule, intrinsicReward, qLearning, type TabularState } from 'omai-engine/agents'
import { makeGridWorld } from 'omai-engine/environments'
import { keyFromPath } from 'omai-engine/random'
import { type Agent, timeLimit, trainAgent } from 'omai-engine/rl'

export const GRID_W = 12
export const GRID_H = 8
/** Cell index = row * GRID_W + column, row 0 at the top (omai's grid-world convention). */
export const START = (GRID_H - 1) * GRID_W
export const GOAL = GRID_W - 1
export const MAX_STEPS = 60
export const GAMMA = 0.95

const MAP = Array.from({ length: GRID_H }, (_, row) =>
  Array.from({ length: GRID_W }, (_, col) => {
    const cell = row * GRID_W + col
    return cell === START ? 'S' : cell === GOAL ? 'G' : '.'
  }).join(''),
)

export type GridLearner = 'epsilon-greedy' | 'count-bonus'
export const GRID_LEARNERS: readonly GridLearner[] = ['epsilon-greedy', 'count-bonus']

export type GridInput = {
  readonly beta: number
  /** Start the bonus learner's action values at β / (1 − γ), the value of a path of unvisited cells. */
  readonly optimisticStart: boolean
  readonly epsilon: number
  readonly episodes: number
  readonly repeats: number
  readonly seed: number
}

export type GridResult = {
  /** Mean visits per cell over a whole run. */
  readonly visits: number[]
  /** Share of runs that reached the goal in each episode. */
  readonly reached: number[]
  /** Mean share of cells entered at least once. */
  readonly coverage: number
  /** Mean number of episodes before the goal was first reached (the run length when never). */
  readonly firstGoal: number
}

export type GridStudy = Record<GridLearner, GridResult>

export function gridEnv() {
  return timeLimit(makeGridWorld({ map: MAP, stepReward: 0, goalReward: 1, slip: 0 }), MAX_STEPS)
}

type AnyAgent = Agent<unknown, number, number>

function learnerFor(
  learner: GridLearner,
  input: GridInput,
  env: ReturnType<typeof gridEnv>,
): { agent: AnyAgent; table: (state: unknown) => TabularState } {
  const options = { alpha: 0.5, gamma: GAMMA, epsilon: input.epsilon }
  if (learner === 'epsilon-greedy')
    return { agent: qLearning(env, options) as AnyAgent, table: (s: unknown) => s as TabularState }
  const initialValue = input.optimisticStart ? input.beta / (1 - GAMMA) : 0
  const agent = intrinsicReward(
    qLearning(env, { ...options, initialValue }),
    countBonusModule(env, { beta: input.beta, on: 'next-state' }),
  )
  return { agent: agent as unknown as AnyAgent, table: (s: unknown) => (s as { agent: TabularState }).agent }
}

export function gridStudy(input: GridInput, progress: (fraction: number) => void = () => {}): GridStudy {
  const env = gridEnv()
  const n = GRID_W * GRID_H
  const out = {} as Record<GridLearner, GridResult>
  GRID_LEARNERS.forEach((learner, li) => {
    const visits = new Array(n).fill(0)
    const reached = new Array(input.episodes).fill(0)
    let coverage = 0
    let firstGoal = 0
    for (let r = 0; r < input.repeats; r++) {
      const { agent, table } = learnerFor(learner, input, env)
      // Both learners share the run keys, so their first steps differ only through what they learn.
      const run = trainAgent(env, agent, {
        episodes: input.episodes,
        key: keyFromPath(input.seed, r),
        checkpoints: false,
      })
      const pairs = table(run.agent).visits
      let seen = 0
      for (let s = 0; s < n; s++) {
        const v = pairs[4 * s] + pairs[4 * s + 1] + pairs[4 * s + 2] + pairs[4 * s + 3]
        visits[s] += v / input.repeats
        if (v > 0 || s === GOAL) seen += 1
      }
      coverage += seen / n / input.repeats
      const first = run.returns.findIndex((g) => g > 0)
      firstGoal += (first < 0 ? input.episodes : first + 1) / input.repeats
      run.returns.forEach((g, e) => (reached[e] += (g > 0 ? 1 : 0) / input.repeats))
      progress((li * input.repeats + r + 1) / (GRID_LEARNERS.length * input.repeats))
    }
    out[learner] = { visits, reached, coverage, firstGoal }
  })
  return out
}
