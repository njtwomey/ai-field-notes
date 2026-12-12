/**
 * DDPG, TD3 and soft actor-critic on Pendulum-v1 in the site worker, for the continuous-control-on-a-pendulum note. One
 * call trains one method on several seeds with omai's training loop and returns, for each run, the episode returns,
 * the step counts at which the episodes ended, the mean return of the final greedy policy over ten seeded starts, and
 * its actor as JSON so the page can roll it out from any start.
 */
import { pendulum } from 'omai-engine/environments'
import type { Json } from 'omai-engine/base'
import { make, recentEpisodes, trainingAlgorithm } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'
import { actorToJson, agentOf, meanReturn, testStarts, type Method } from '../_shared/pendulum-control'

export interface PendulumInput {
  readonly method: Method
  /** Environment steps per run (200 per episode). */
  readonly steps: number
  readonly seeds: number
  readonly firstSeed: number
}

export interface PendulumRun {
  readonly seed: number
  readonly endSteps: number[]
  readonly returns: number[]
  /** The final greedy policy's mean return over the ten test starts. */
  readonly testReturn: number
  readonly actor: Json
}

/** Train one method on `seeds` seeds from `firstSeed`. */
export function pendulumRuns(input: PendulumInput, progress: (fraction: number) => void): PendulumRun[] {
  const starts = testStarts(10)
  const runs: PendulumRun[] = []
  for (let i = 0; i < input.seeds; i++) {
    const seed = input.firstSeed + i
    const env = make(pendulum)
    const agent = agentOf(input.method)
    const endSteps: number[] = []
    const returns: number[] = []
    let episodes = 0
    let last: ReturnType<typeof agent.init> | undefined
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
      last = state.agent
      if (state.totalSteps % 200 === 0) progress((i + state.totalSteps / input.steps) / input.seeds)
    }
    const final = last
    const actor = final ? actorToJson(final) : null
    const policy = final ? (o: readonly number[]) => agent.greedy(final, o) : () => [0]
    runs.push({ seed, endSteps, returns, testReturn: meanReturn(policy, starts), actor })
  }
  return runs
}
