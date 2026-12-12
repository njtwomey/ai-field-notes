/**
 * Four policy-gradient methods on cart-pole in the site worker, for the policy-gradient-methods-on-cart-pole note:
 * omai's `reinforce` without and with a learned value baseline, `a2c` and `ppo`, each with one hidden layer of 32
 * tanh units and gamma = 0.99, trained on CartPole-v1 by omai's training loop. One call trains one method on several
 * seeds and returns each run's episode returns and the step counts at which the episodes ended.
 */
import { a2c, ppo, reinforce } from 'omai-engine/agents'
import { cartPole } from 'omai-engine/environments'
import { make, recentEpisodes, trainingAlgorithm } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'
import type { Run } from '../_shared/learning-curves'

export type Method = 'reinforce' | 'baseline' | 'a2c' | 'ppo'

export interface CartPoleInput {
  readonly method: Method
  /** Environment steps per run. */
  readonly steps: number
  readonly seeds: number
  readonly firstSeed: number
}

/** The agents and their settings; the learning rates are each method's own usual scale. */
function agentOf(method: Method, env: Parameters<typeof ppo>[0]) {
  const hidden = [32]
  switch (method) {
    case 'reinforce':
      return reinforce<number>(env, { hidden, baseline: 'none', learningRate: 0.01 })
    case 'baseline':
      return reinforce<number>(env, { hidden, baseline: 'value', learningRate: 0.01 })
    case 'a2c':
      return a2c<number>(env, { hidden, learningRate: 0.007, nSteps: 5 })
    case 'ppo':
      return ppo<number>(env, { hidden, nSteps: 256, batchSize: 64, nEpochs: 10, learningRate: 0.003 })
  }
}

/** Train one method on `seeds` seeds from `firstSeed`. */
export function cartPoleRuns(input: CartPoleInput, progress: (fraction: number) => void): Run[] {
  const runs: Run[] = []
  for (let i = 0; i < input.seeds; i++) {
    const seed = input.firstSeed + i
    const env = make(cartPole)
    const agent = agentOf(input.method, env)
    const endSteps: number[] = []
    const returns: number[] = []
    let episodes = 0
    // iterate stops after maxSteps, a fixed count.
    for (const { state } of iterate(trainingAlgorithm(env, agent, { checkpoints: false }), {
      seed,
      maxSteps: input.steps,
    })) {
      if (state.episode !== episodes) {
        episodes = state.episode
        returns.push(recentEpisodes(state, 1).returns[0])
        endSteps.push(state.totalSteps)
      }
      if (state.totalSteps % 1000 === 0) progress((i + state.totalSteps / input.steps) / input.seeds)
    }
    runs.push({ seed, endSteps, returns })
  }
  return runs
}
