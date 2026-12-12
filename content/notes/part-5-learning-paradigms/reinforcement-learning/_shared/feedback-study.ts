/**
 * The overview figure's study: one stream of experience in a small grid world, read by three learners that receive
 * different feedback. The supervised learner is told the optimal action in every state it visits and counts the labels
 * (omai `tabularBehaviourCloning`). The bandit learner sees each step's reward and nothing after it: Q-learning with
 * discount 0. The reinforcement learner sees the same rewards and bootstraps from the next state: Q-learning with
 * discount `gamma`. The data come from a uniformly random behaviour policy (omai `randomAgent`, `collectDataset`),
 * so the three differ only in the feedback they learn from. The optimal actions come from omai `valueIteration` on the
 * world's own model.
 */
import { collectDataset, qLearning, randomAgent, tabularBehaviourCloning, type TabularState } from 'omai-engine/agents'
import { makeGridWorld } from 'omai-engine/environments'
import { mdpFromEnv, timeLimit, type Transition, valueIteration } from 'omai-engine/rl'
import { keyFromPath } from 'omai-engine/random'

/** A 5 by 5 room: start S bottom left, goal G top right, a wall across the second row and one block below it. */
export const FEEDBACK_MAP = ['....G', '.###.', '.....', '.#...', 'S....']
export const FEEDBACK_COLS = 5
export const FEEDBACK_CELLS = 25
/** The discount the optimal actions are computed with; any discount in (0, 1) gives the same shortest-path actions. */
const OPTIMAL_GAMMA = 0.95
/** A random walk that has not reached the goal after this many steps starts again from S. */
const EPISODE_CAP = 200
const N_ACTIONS = 4
/** Action values closer than this count as tied. */
const TIE = 1e-12

export type Learner = 'supervised' | 'bandit' | 'rl'
export const LEARNERS: readonly Learner[] = ['supervised', 'bandit', 'rl']

export interface FeedbackInput {
  /** Transitions of random experience. */
  readonly steps: number
  /** Step size of the two Q-learners. */
  readonly alpha: number
  /** Discount of the reinforcement learner (the bandit learner uses 0). */
  readonly gamma: number
  readonly seed: number
}

export interface FeedbackResult {
  readonly input: FeedbackInput
  /** Transitions seen at each checkpoint, from 0. */
  readonly t: number[]
  /** Share of the non-goal open cells, in percent, whose greedy action is optimal, per learner and checkpoint. */
  readonly solved: Record<Learner, number[]>
  /**
   * The greedy arrows per learner and checkpoint, [N, E, S, W] one-hot per cell and flattened; zero where the learner
   * has no unique best action (no label yet, or tied values).
   */
  readonly arrows: Record<Learner, number[][]>
  /** Episodes of the random walk that reached the goal by each checkpoint. */
  readonly goals: number[]
  /** Non-goal open cells, the denominator of `solved`. */
  readonly cells: number
}

/** The unique greedy action of a row of action values, or -1 when the best value is tied. */
function uniqueGreedy(Q: ArrayLike<number>, s: number): number {
  let best = -1
  let top = -Infinity
  let tied = false
  for (let a = 0; a < N_ACTIONS; a++) {
    const v = Q[s * N_ACTIONS + a] ?? 0
    if (v > top + TIE) {
      top = v
      best = a
      tied = false
    } else if (Math.abs(v - top) <= TIE) tied = true
  }
  return tied ? -1 : best
}

/** One-hot arrows of a policy given as one action (or -1) per cell. */
function oneHot(actions: readonly number[]): number[] {
  const out = new Array<number>(FEEDBACK_CELLS * N_ACTIONS).fill(0)
  actions.forEach((a, s) => {
    if (a >= 0) out[s * N_ACTIONS + a] = 1
  })
  return out
}

export function feedbackStudy(input: FeedbackInput): FeedbackResult {
  const world = makeGridWorld({ map: FEEDBACK_MAP, stepReward: 0, goalReward: 1, slip: 0 })
  const env = timeLimit(world, EPISODE_CAP)
  const optimal = valueIteration(mdpFromEnv(world, OPTIMAL_GAMMA)).Q.map((q) => {
    const top = Math.max(...q)
    return q.map((v) => v > top - 1e-9)
  })
  const open: number[] = []
  FEEDBACK_MAP.forEach((row, r) =>
    [...row].forEach((ch, c) => {
      if (ch !== '#' && ch !== 'G') open.push(r * FEEDBACK_COLS + c)
    }),
  )

  const walker = randomAgent(env)
  const data = collectDataset(env, (o, k) => walker.act(null, o, k), { steps: input.steps, seed: input.seed }).slice(
    0,
    input.steps,
  )

  const rlAgent = qLearning(env, { alpha: input.alpha, gamma: input.gamma, epsilon: 0 })
  const banditAgent = qLearning(env, { alpha: input.alpha, gamma: 0, epsilon: 0 })
  let rlState: TabularState = rlAgent.init(keyFromPath(input.seed, 0))
  let banditState: TabularState = banditAgent.init(keyFromPath(input.seed, 1))
  const labelled: Transition<number, number>[] = []
  const labelledCells = new Set<number>()

  const every = Math.max(1, Math.round(input.steps / 120))
  const t: number[] = []
  const goals: number[] = []
  const solved: Record<Learner, number[]> = { supervised: [], bandit: [], rl: [] }
  const arrows: Record<Learner, number[][]> = { supervised: [], bandit: [], rl: [] }
  let reached = 0

  const record = (seen: number) => {
    const cloned =
      labelled.length > 0 ? tabularBehaviourCloning(labelled, { nStates: FEEDBACK_CELLS, nActions: N_ACTIONS }) : []
    const policies: Record<Learner, number[]> = {
      supervised: Array.from({ length: FEEDBACK_CELLS }, (_, s) => (labelledCells.has(s) ? (cloned[s] ?? -1) : -1)),
      bandit: Array.from({ length: FEEDBACK_CELLS }, (_, s) => uniqueGreedy(banditState.Q, s)),
      rl: Array.from({ length: FEEDBACK_CELLS }, (_, s) => uniqueGreedy(rlState.Q, s)),
    }
    for (const learner of LEARNERS) {
      const policy = policies[learner]
      const right = open.filter((s) => {
        const a = policy[s] ?? -1
        return a >= 0 && (optimal[s]?.[a] ?? false)
      }).length
      solved[learner].push((100 * right) / open.length)
      arrows[learner].push(oneHot(policy))
    }
    t.push(seen)
    goals.push(reached)
  }

  record(0)
  data.forEach((transition, i) => {
    rlState = rlAgent.learn(rlState, transition, keyFromPath(input.seed, 2, i))
    banditState = banditAgent.learn(banditState, transition, keyFromPath(input.seed, 3, i))
    labelled.push({ ...transition, action: optimal[transition.observation]?.indexOf(true) ?? 0 })
    labelledCells.add(transition.observation)
    if (transition.terminated) reached++
    if ((i + 1) % every === 0 || i === data.length - 1) record(i + 1)
  })

  return { input, t, solved, arrows, goals, cells: open.length }
}
