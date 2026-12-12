/**
 * Episodes of an ε-greedy policy on a grid task, for the agent–environment loop: the task's model as an omai tabular
 * environment (`tabularEnv`), its optimal action values (`valueIteration`), the ε-greedy policy on them
 * (`epsilonGreedy`, `epsilonGreedyProbabilities`), that policy's exact values (`policyEvaluation`) and seeded
 * episodes (`runEpisode`), with each step's move classified as ahead, sideways or blocked.
 */
import { keyFromPath } from 'omai-engine/random'
import {
  epsilonGreedy,
  epsilonGreedyProbabilities,
  policyEvaluation,
  runEpisode,
  tabularEnv,
  valueIteration,
} from 'omai-engine/rl'
import { scene } from 'omai-engine/scene'
import { type GridModel, omaiMdp } from './planning'

/** The move of each action (up, right, down, left) in cells, y up. */
const MOVES: readonly (readonly [number, number])[] = [
  [0, 1],
  [1, 0],
  [0, -1],
  [-1, 0],
]

/** One step of an episode: S_t, A_t, R_{t+1}, S_{t+1} and where the move went. */
export type LoopStep = {
  readonly state: number
  readonly action: number
  readonly reward: number
  readonly next: number
  readonly outcome: 'ahead' | 'sideways' | 'blocked'
}

/** An episode as steps, with its discounted return so far after each step (`returns[0] = 0`). */
export type LoopEpisode = {
  readonly steps: readonly LoopStep[]
  readonly returns: readonly number[]
  readonly terminated: boolean
}

export type LoopOptions = {
  /** Probability of a uniformly random action instead of the greedy one. */
  readonly epsilon: number
  readonly episodes: number
  readonly seed: number
  /** Step cap per episode. */
  readonly maxSteps: number
}

/**
 * Episodes of the ε-greedy policy on the optimal action values of a grid model, from `start`, with the exact values
 * of that policy and of the optimal one. Episode i uses the key `keyFromPath(seed, i)`, so raising the count keeps
 * the earlier episodes.
 */
export function gridEpisodes(model: GridModel, width: number, start: number, options: LoopOptions) {
  const mdp = omaiMdp(model)
  const star = valueIteration(mdp, { tol: 1e-12 })
  const probs = star.Q.map((q) => epsilonGreedyProbabilities(q, options.epsilon))
  const values = policyEvaluation(mdp, probs)
  const env = tabularEnv({
    id: 'GridTask-v0',
    description: 'a grid task of the site',
    nStates: model.states,
    nActions: model.actions,
    initial: Array.from({ length: model.states }, (_, s) => (s === start ? 1 : 0)),
    transitions: (s, a) =>
      (model.outcomes[s * model.actions + a] ?? []).map(({ p, next, reward }) => ({
        probability: p,
        state: next,
        reward,
        terminated: model.terminal[next] === 1,
      })),
    render: () => scene(1, 1, []),
  })
  const policy = (s: number, k: Parameters<typeof epsilonGreedy>[2]) => epsilonGreedy(star.Q[s], options.epsilon, k)
  const xy = (s: number) => [s % width, Math.floor(s / width)] as const
  const episodes: LoopEpisode[] = Array.from({ length: options.episodes }, (_, i) => {
    const ep = runEpisode(env, policy, keyFromPath(options.seed, i), { maxSteps: options.maxSteps })
    const steps = ep.actions.map((action, t): LoopStep => {
      const state = ep.states[t]
      const next = ep.states[t + 1]
      const [x0, y0] = xy(state)
      const [x1, y1] = xy(next)
      const [dx, dy] = MOVES[action]
      const outcome = x1 === x0 && y1 === y0 ? 'blocked' : x1 - x0 === dx && y1 - y0 === dy ? 'ahead' : 'sideways'
      return { state, action, reward: ep.rewards[t], next, outcome }
    })
    const returns = [0]
    steps.forEach((st, t) => returns.push(returns[t] + mdp.gamma ** t * st.reward))
    return { steps, returns, terminated: ep.terminated }
  })
  return { optimalValues: star.V, values, greedy: star.policy, episodes }
}
