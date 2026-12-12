/**
 * Reward learning from simulated preferences on the 5 x 5 grid: a hidden reward linear in three cell features (goal,
 * mud, a coin cell), a pool of short random-walk segments (omai `runEpisode` via `sampleTrajectories`), a simulated
 * rater who prefers segment 1 with probability sigma(theta* . (Phi_1 - Phi_2)) (Bradley–Terry on summed features), and a
 * reward model fitted after every answer by L2-penalised logistic regression without intercept on the feature
 * differences (omai `preferenceRewardModel`), kept at zero until both answers have been seen. Queries are drawn at
 * random or chosen to be most informative (omai `selectQuery` with the `information` rule): among candidate pairs, the
 * one with the largest p (1 - p) d' A^-1 d, where p is the model's probability for the pair, d its feature difference
 * and A = I + sum of p_i (1 - p_i) d_i d_i' over the answered pairs (the Fisher information of the logistic model, so the
 * score is the gain in log-determinant, a D-optimal design). Each learnt reward is judged by the true return of the
 * policy that is optimal for it (omai `valueIteration`, `policyEvaluation`).
 */
import { preferenceRewardModel, selectQuery } from 'omai-engine/agents'
import { keyFromPath, randint, uniform } from 'omai-engine/random'
import { policyEvaluation, valueIteration } from 'omai-engine/rl'
import { toFlat } from 'omai-engine/tensor'
import { gridMdp, type GridSpec, linearReward, sampleTrajectories } from './gridworld'
import { GRID, MUD } from './irl-study'

export const GOAL = 24
export const COIN = 20
export const SEGMENT = 8
const POOL = 300
const CANDIDATES = 60
const UNIFORM = Array.from({ length: GRID.width * GRID.height }, () => [0.25, 0.25, 0.25, 0.25])

/** Features per cell: [is the goal, is mud, is the coin]. */
export const FEATURES = Array.from({ length: GRID.width * GRID.height }, (_, s) => [
  s === GOAL ? 1 : 0,
  MUD.includes(s) ? 1 : 0,
  s === COIN ? 1 : 0,
])

export type Strategy = 'random' | 'informative'

export type PreferenceInput = {
  readonly theta: readonly number[]
  readonly queries: number
  readonly repeats: number
  readonly seed: number
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))
const dot = (a: readonly number[], b: readonly number[]) => a.reduce((acc, x, i) => acc + x * (b[i] ?? 0), 0)
const ESTIMATOR = preferenceRewardModel({ alpha: 0.01 })

/** Summed features of each segment of a seeded pool of random-walk segments from random cells. */
function segmentPool(seed: number): number[][] {
  const n = GRID.width * GRID.height
  const starts = toFlat(randint(keyFromPath(seed, 0), [POOL], 0, n))
  return starts.map((s0, i) => {
    const g: GridSpec = { ...GRID, start: s0 }
    const [path] = sampleTrajectories(g, UNIFORM, 1, SEGMENT, seed * 1000 + i + 1)
    return FEATURES[0].map((_, j) => path.reduce((acc, s) => acc + (FEATURES[s]?.[j] ?? 0), 0))
  })
}

/** The true value at the start of the policy that is optimal for reward weights `theta`. */
function trueValueOf(theta: readonly number[], truth: ReturnType<typeof gridMdp>): number {
  const greedy = valueIteration(gridMdp(GRID, linearReward(FEATURES, theta))).policy
  return policyEvaluation(truth, greedy)[GRID.start] ?? 0
}

export type PreferenceRun = {
  /** Learnt weights after each answer. */
  readonly theta: number[][]
  /** Regret of the policy optimal for the learnt reward, after each answer. */
  readonly regret: number[]
}

/** One run of the query-answer-refit loop. */
function runOnce(input: PreferenceInput, strategy: Strategy, repeat: number): PreferenceRun {
  const truth = gridMdp(GRID, linearReward(FEATURES, input.theta))
  const best = policyEvaluation(truth, valueIteration(truth).policy)[GRID.start] ?? 0
  const pool = segmentPool(input.seed * 100 + repeat)
  const x: number[][] = []
  const y: number[] = []
  let model = ESTIMATOR.prior(FEATURES[0].length)
  const out: PreferenceRun = { theta: [], regret: [] }
  for (let q = 0; q < input.queries; q++) {
    const pairs = toFlat(randint(keyFromPath(input.seed, repeat, q, 1), [2 * CANDIDATES], 0, POOL))
    const candidates = Array.from({ length: CANDIDATES }, (_, c) =>
      pool[pairs[2 * c]].map((f, j) => f - pool[pairs[2 * c + 1]][j]),
    )
    const pick = strategy === 'informative' ? selectQuery(model, candidates, x, 'information') : 0
    const diff = pool[pairs[2 * pick]].map((f, j) => f - pool[pairs[2 * pick + 1]][j])
    const u = toFlat(uniform(keyFromPath(input.seed, repeat, q, 2), [1]))[0]
    x.push(diff)
    y.push(u < sigmoid(dot(input.theta, diff)) ? 1 : 0)
    if (y.some((v) => v === 1) && y.some((v) => v === 0)) model = ESTIMATOR.fit(x, y)
    out.theta.push([...model.weights])
    out.regret.push(best - trueValueOf(model.weights, truth))
  }
  return out
}

export type PreferenceStudy = {
  readonly random: PreferenceRun[]
  readonly informative: PreferenceRun[]
  readonly best: number
}

/** Both query strategies, `repeats` times each with fresh segment pools and answers. */
export function preferenceStudy(input: PreferenceInput, progress: (fraction: number) => void): PreferenceStudy {
  const random: PreferenceRun[] = []
  const informative: PreferenceRun[] = []
  for (let r = 0; r < input.repeats; r++) {
    random.push(runOnce(input, 'random', r))
    informative.push(runOnce(input, 'informative', r))
    progress((r + 1) / input.repeats)
  }
  const truth = gridMdp(GRID, linearReward(FEATURES, input.theta))
  return { random, informative, best: policyEvaluation(truth, valueIteration(truth).policy)[GRID.start] ?? 0 }
}
