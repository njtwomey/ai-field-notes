/**
 * The step-size study of expected SARSA, in the site's stage worker: SARSA, expected SARSA and Q-learning (omai
 * `sarsa`, `expectedSarsa`, `qLearning`) on cliff walking for a grid of step sizes, with the mean reward per
 * episode over the first episodes of learning (Sutton and Barto's interim performance, Figure 6.3), averaged over runs.
 */
import { expectedSarsa, qLearning, sarsa } from 'omai-engine/agents'
import { cliffWalking } from 'omai-engine/environments'
import { make, trainAgent } from 'omai-engine/rl'
import { nullTracer } from 'omai-engine/trace'

export type StepSizeMethod = 'sarsa' | 'expected-sarsa' | 'q-learning'

export const STEP_SIZE_METHODS: readonly StepSizeMethod[] = ['sarsa', 'expected-sarsa', 'q-learning']

export interface StepSizeInput {
  /** The step sizes, increasing. */
  readonly alphas: readonly number[]
  readonly episodes: number
  readonly runs: number
  readonly epsilon: number
  readonly seed: number
}

export interface StepSizeResult {
  readonly input: StepSizeInput
  /** For each method, the mean reward per episode at each step size, averaged over the episodes and the runs. */
  readonly curves: { readonly method: StepSizeMethod; readonly reward: number[] }[]
}

/** Guards against an early episode wandering for ever; far above any learnt episode's length. */
const MAX_STEPS = 2000
const CLIFF = make(cliffWalking, {}, { maxEpisodeSteps: MAX_STEPS })

function meanReward(method: StepSizeMethod, alpha: number, input: StepSizeInput, seed: number): number {
  const options = { alpha, gamma: 1, epsilon: input.epsilon }
  const train = { episodes: input.episodes, seed, checkpoints: false, tracer: nullTracer }
  const returns =
    method === 'sarsa'
      ? trainAgent(CLIFF, sarsa(CLIFF, options), train).returns
      : method === 'expected-sarsa'
        ? trainAgent(CLIFF, expectedSarsa(CLIFF, options), train).returns
        : trainAgent(CLIFF, qLearning(CLIFF, options), train).returns
  return returns.reduce((a, b) => a + b, 0) / Math.max(1, returns.length)
}

export function stepSizeStudy(input: StepSizeInput, progress: (fraction: number) => void): StepSizeResult {
  const total = STEP_SIZE_METHODS.length * input.alphas.length * input.runs
  let done = 0
  const curves = STEP_SIZE_METHODS.map((method) => ({
    method,
    reward: input.alphas.map((alpha) => {
      let sum = 0
      for (let r = 0; r < input.runs; r++) {
        // The same seed for every method and step size within a run.
        sum += meanReward(method, alpha, input, input.seed * 1000 + r)
        done += 1
        progress(done / total)
      }
      return sum / input.runs
    }),
  }))
  return { input, curves }
}
