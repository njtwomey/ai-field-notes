/**
 * The maximisation-bias study, in the site's stage worker: Q-learning, double Q-learning and expected SARSA (omai
 * `qLearning`, `doubleQLearning`, `expectedSarsa`) on the maximisation-bias MDP, with the share of episodes that
 * start with left, per episode, averaged over runs, and the learnt value of left at A after the last episode.
 */
import { doubleQLearning, expectedSarsa, qLearning, type TabularState } from 'omai-engine/agents'
import { foldIn, type Key, keyFromPath } from 'omai-engine/random'
import { type Agent, type Env, epsilonGreedy } from 'omai-engine/rl'
import { actionsAt, LEFT, maximisationBiasMdp, STATE_A, stepKey } from './maximisation-bias'

export type BiasMethod = 'q-learning' | 'double-q-learning' | 'expected-sarsa'

export interface BiasInput {
  /** Actions at state B (at least 2). */
  readonly branches: number
  readonly episodes: number
  readonly runs: number
  readonly alpha: number
  readonly epsilon: number
  readonly seed: number
}

export interface BiasCurve {
  readonly method: BiasMethod
  /** Share of runs whose episode e starts with left, for e = 1 … episodes. */
  readonly left: number[]
  /** The learnt Q(A, left) after the last episode, averaged over runs (the true value is -0.1). */
  readonly valueLeft: number
}

export interface BiasResult {
  readonly input: BiasInput
  readonly curves: BiasCurve[]
}

export const BIAS_METHODS: readonly BiasMethod[] = ['q-learning', 'double-q-learning', 'expected-sarsa']

/** One run: the action at A in every episode (1 = left) and the final Q(A, left). */
function run<G extends TabularState>(
  env: Env<number, number, number>,
  agent: Agent<G, number, number>,
  input: BiasInput,
  runKey: Key,
): { left: number[]; valueLeft: number } {
  const nA = Math.max(2, input.branches)
  let s = agent.init(foldIn(runKey, 0))
  const episodesKey = foldIn(runKey, 1)
  const left = new Array<number>(input.episodes).fill(0)
  for (let e = 0; e < input.episodes; e++) {
    let state = STATE_A
    // Every episode is at most two steps: A, then possibly B.
    for (let t = 0; t < 2; t++) {
      const k = stepKey(episodesKey, e, t)
      const row = s.Q.subarray(state * nA, state * nA + nA)
      // Ties among the greedy actions are broken at random: the first maximiser would send every tied row to right.
      const legal = actionsAt(state, input.branches)
      const a = epsilonGreedy(row, input.epsilon, foldIn(k, 0), { ties: 'random', legal })
      if (t === 0) left[e] = a === LEFT ? 1 : 0
      const o = env.step(state, a, foldIn(k, 1))
      s = agent.learn(
        s,
        {
          observation: state,
          action: a,
          reward: o.reward,
          nextObservation: o.observation,
          terminated: o.terminated,
          truncated: false,
        },
        foldIn(k, 2),
      )
      if (o.terminated) break
      state = o.state
    }
  }
  return { left, valueLeft: s.Q[STATE_A * nA + LEFT] ?? 0 }
}

/** One run of one method with the run's key (the same key for every method, so they see the same reward draws). */
function runMethod(method: BiasMethod, env: Env<number, number, number>, input: BiasInput, runKey: Key) {
  const options = { alpha: input.alpha, gamma: 1, epsilon: input.epsilon }
  if (method === 'q-learning') return run(env, qLearning(env, options), input, runKey)
  if (method === 'double-q-learning') return run(env, doubleQLearning(env, options), input, runKey)
  return run(env, expectedSarsa(env, options), input, runKey)
}

export function maximisationBiasStudy(input: BiasInput, progress: (fraction: number) => void): BiasResult {
  const env = maximisationBiasMdp(input.branches)
  const totals = BIAS_METHODS.map(() => ({ left: new Array<number>(input.episodes).fill(0), valueLeft: 0 }))
  for (let r = 0; r < input.runs; r++) {
    const runKey = keyFromPath(input.seed, r)
    BIAS_METHODS.forEach((method, i) => {
      const out = runMethod(method, env, input, runKey)
      const total = totals[i]!
      out.left.forEach((v, e) => {
        total.left[e]! += v / input.runs
      })
      total.valueLeft += out.valueLeft / input.runs
    })
    progress((r + 1) / input.runs)
  }
  return { input, curves: BIAS_METHODS.map((method, i) => ({ method, ...totals[i]! })) }
}
