/**
 * The Dyna figures' runs, in the site's stage worker. `dynaMazeStudy` trains Q-learning (Dyna-Q with no planning steps)
 * and Dyna-Q with n planning steps (omai `dynaQ`) on Sutton and Barto's Dyna maze, averages the steps per episode over
 * several runs and keeps, for the first run, the greedy arrows after every episode. `changingMazeStudy` runs Dyna-Q and
 * Dyna-Q+ (`kappa` > 0) on omai's blocking or shortcut maze and returns the cumulative reward against time steps.
 */
import { dynaQ } from 'omai-engine/agents'
import { makeChangingMaze, makeGridWorld, type ChangingMazeKind } from 'omai-engine/environments'
import { timeLimit, trainingAlgorithm } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'
import { DYNA_CELLS, DYNA_MAZE } from './mazes'

const N_CELLS = DYNA_CELLS
const N_ACTIONS = 4
/** A cap on one episode; an early Q-learning episode wanders for several hundred steps. */
const EPISODE_CAP = 5000

export interface DynaMazeInput {
  /** Planning steps per real step of the Dyna-Q agent. */
  readonly n: number
  readonly episodes: number
  readonly runs: number
  readonly seed: number
  readonly alpha: number
  readonly epsilon: number
}

export interface DynaMazeResult {
  readonly input: DynaMazeInput
  /** Steps per episode averaged over the runs: Q-learning (n = 0) and Dyna-Q with n planning steps. */
  readonly qLearning: number[]
  readonly dyna: number[]
  /**
   * The greedy arrows of the first run after each episode (index 0 is before any learning), one [N, E, S, W] row per
   * cell, flattened: a one-hot row where the cell's largest value is positive, zeros where nothing has reached it.
   */
  readonly qArrows: number[][]
  readonly dynaArrows: number[][]
}

/** The greedy arrows of a Q table (cells by actions, row-major): one-hot on the best action where its value is positive. */
function arrows(Q: ArrayLike<number>): number[] {
  const out = new Array<number>(N_CELLS * N_ACTIONS).fill(0)
  for (let c = 0; c < N_CELLS; c++) {
    let best = 0
    for (let a = 1; a < N_ACTIONS; a++) if ((Q[c * N_ACTIONS + a] ?? 0) > (Q[c * N_ACTIONS + best] ?? 0)) best = a
    if ((Q[c * N_ACTIONS + best] ?? 0) > 0) out[c * N_ACTIONS + best] = 1
  }
  return out
}

/** One run of Dyna-Q (n = 0 is Q-learning): the length of every episode and, if asked, the arrows after each one. */
function mazeRun(input: DynaMazeInput, n: number, seed: number, keepArrows: boolean) {
  const env = timeLimit(makeGridWorld({ map: DYNA_MAZE, stepReward: 0, goalReward: 1, slip: 0 }), EPISODE_CAP)
  const agent = dynaQ(env, { planningSteps: n, alpha: input.alpha, gamma: 0.95, epsilon: input.epsilon })
  const alg = trainingAlgorithm(env, agent, { episodes: input.episodes, checkpoints: false })
  const snapshots: number[][] = keepArrows ? [arrows(new Float64Array(N_CELLS * N_ACTIONS))] : []
  let seen = 0
  let lengths: readonly number[] = []
  for (const { state } of iterate(alg, { seed, maxSteps: input.episodes * EPISODE_CAP })) {
    if (keepArrows && state.episode > seen) {
      seen = state.episode
      snapshots.push(arrows(state.agent.Q))
    }
    lengths = state.lengths
  }
  return { lengths, snapshots }
}

export function dynaMazeStudy(input: DynaMazeInput, progress: (fraction: number) => void): DynaMazeResult {
  const totals = [0, 1].map(() => new Array<number>(input.episodes).fill(0))
  const keep: number[][][] = [[], []]
  const ns = [0, input.n]
  for (let r = 0; r < input.runs; r++) {
    for (let m = 0; m < 2; m++) {
      const run = mazeRun(input, ns[m] ?? 0, input.seed * 1000 + r, r === 0)
      run.lengths.forEach((len, e) => {
        if (e < input.episodes) totals[m]![e]! += len / input.runs
      })
      if (r === 0) keep[m] = run.snapshots
      progress((2 * r + m + 1) / (2 * input.runs))
    }
  }
  return { input, qLearning: totals[0]!, dyna: totals[1]!, qArrows: keep[0]!, dynaArrows: keep[1]! }
}

export interface ChangingMazeInput {
  readonly kind: ChangingMazeKind
  readonly n: number
  readonly kappa: number
  readonly steps: number
  readonly runs: number
  readonly seed: number
}

export interface ChangingMazeResult {
  readonly input: ChangingMazeInput
  /** The time steps at which the curves are sampled. */
  readonly t: number[]
  /** Cumulative reward (goals reached) at each sampled step, averaged over the runs. */
  readonly dynaQ: number[]
  readonly dynaQPlus: number[]
}

/** Every `SAMPLE`th step is kept in the curves. */
const SAMPLE = 10

/** Goals reached by each step of one run: each episode that ends at the goal pays 1 at its last step. */
function cumulative(input: ChangingMazeInput, kappa: number, seed: number): number[] {
  const env = makeChangingMaze({ kind: input.kind })
  const agent = dynaQ(env, { planningSteps: input.n, kappa, alpha: 1, gamma: 0.95, epsilon: 0.1 })
  let last: { returns: readonly number[]; episodeStarts: readonly number[] } = { returns: [], episodeStarts: [0] }
  for (const { state } of iterate(trainingAlgorithm(env, agent, { checkpoints: false }), {
    seed,
    maxSteps: input.steps,
  }))
    last = state
  const perStep = new Array<number>(input.steps + 1).fill(0)
  last.returns.forEach((ret, e) => {
    const end = last.episodeStarts[e + 1]
    if (end !== undefined && end <= input.steps) perStep[end]! += ret
  })
  for (let t = 1; t <= input.steps; t++) perStep[t]! += perStep[t - 1]!
  return perStep.filter((_, t) => t % SAMPLE === 0)
}

export function changingMazeStudy(input: ChangingMazeInput, progress: (fraction: number) => void): ChangingMazeResult {
  const t = Array.from({ length: Math.floor(input.steps / SAMPLE) + 1 }, (_, i) => i * SAMPLE)
  const mean = [new Array<number>(t.length).fill(0), new Array<number>(t.length).fill(0)]
  const kappas = [0, input.kappa]
  for (let r = 0; r < input.runs; r++)
    for (let m = 0; m < 2; m++) {
      cumulative(input, kappas[m] ?? 0, input.seed * 1000 + r).forEach((v, i) => {
        mean[m]![i]! += v / input.runs
      })
      progress((2 * r + m + 1) / (2 * input.runs))
    }
  return { input, t, dynaQ: mean[0]!, dynaQPlus: mean[1]! }
}
