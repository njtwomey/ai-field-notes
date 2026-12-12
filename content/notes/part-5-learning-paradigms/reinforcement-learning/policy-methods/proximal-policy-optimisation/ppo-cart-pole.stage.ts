/**
 * PPO on cart-pole in the site worker: omai's `ppo` agent (a 32-unit actor-critic, rollouts of 256 steps, minibatches
 * of 64, GAE with λ = 0.95, advantages standardised per minibatch) trained on CartPole-v1 by omai's training loop.
 * One run uses the clip range ε asked for; an optional second run is the same agent with the clip range so wide that it
 * never binds, so the two differ only in clipping. Each run keeps its episode returns and, after every update, the
 * approximate KL divergence between the policies before and after it and the fraction of samples clipped.
 */
import { ppo } from 'omai-engine/agents'
import { cartPole } from 'omai-engine/environments'
import { make, recentEpisodes, trainingAlgorithm } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'

export interface PpoCartPoleInput {
  readonly clipRange: number
  readonly epochs: number
  readonly learningRate: number
  /** Environment steps per run. */
  readonly steps: number
  readonly seed: number
  /** Also train the same agent without clipping. */
  readonly compare: boolean
}

export interface PpoRun {
  readonly label: string
  /** The return of each finished episode and the total step count at which it ended. */
  readonly returns: number[]
  readonly endSteps: number[]
  /** After each update: the step count, the approximate KL divergence and the clipped fraction. */
  readonly updateSteps: number[]
  readonly approxKl: number[]
  readonly clipFraction: number[]
}

export interface PpoCartPole {
  readonly runs: PpoRun[]
}

/** A clip range no ratio reaches in practice: the clipped objective is then the plain surrogate. */
const NO_CLIP = 100

function trainOne(input: PpoCartPoleInput, clipRange: number, label: string, report: (f: number) => void): PpoRun {
  const env = make(cartPole)
  const agent = ppo<number>(env, {
    hidden: [32],
    nSteps: 256,
    batchSize: 64,
    nEpochs: input.epochs,
    clipRange,
    learningRate: input.learningRate,
  })
  const returns: number[] = []
  const endSteps: number[] = []
  const updateSteps: number[] = []
  const approxKl: number[] = []
  const clipFraction: number[] = []
  let updates = 0
  let episodes = 0
  // iterate stops after maxSteps, a fixed count.
  for (const { state } of iterate(trainingAlgorithm(env, agent, { checkpoints: false }), {
    seed: input.seed,
    maxSteps: input.steps,
  })) {
    if (state.episode !== episodes) {
      episodes = state.episode
      returns.push(recentEpisodes(state, 1).returns[0])
      endSteps.push(state.totalSteps)
    }
    if (state.agent.updates !== updates) {
      updates = state.agent.updates
      updateSteps.push(state.totalSteps)
      approxKl.push(state.agent.stats.approxKl ?? 0)
      clipFraction.push(state.agent.stats.clipFraction ?? 0)
    }
    if (state.totalSteps % 1000 === 0) report(state.totalSteps / input.steps)
  }
  return { label, returns, endSteps, updateSteps, approxKl, clipFraction }
}

/** Train PPO with the given clip range, and without clipping when asked. */
export function ppoCartPole(input: PpoCartPoleInput, progress: (fraction: number) => void): PpoCartPole {
  const n = input.compare ? 2 : 1
  const runs = [trainOne(input, input.clipRange, 'clipped', (f) => progress(f / n))]
  if (input.compare) runs.push(trainOne(input, NO_CLIP, 'not clipped', (f) => progress((1 + f) / n)))
  return { runs }
}
