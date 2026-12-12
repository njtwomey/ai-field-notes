/**
 * Adversarial imitation on the feature grid with exact occupancy measures: the expert is soft-optimal under the true
 * reward (omai `softValueIteration`), and omai's `tabularAdversarialImitation` runs the rounds: the discriminator is set
 * to its optimum for the current occupancies, D(s, a) = rho_E / (rho_E + rho_pi), the policy is rewarded with
 * -log(1 - D(s, a)) and takes one mirror-descent step on that reward's advantages, pi <- pi exp(eta A) normalised. A
 * tabular stand-in for GAIL's discriminator network and TRPO or PPO step.
 */
import { softValueIteration, tabularAdversarialImitation } from 'omai-engine/agents'
import { occupancyMeasure, policyEvaluation } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'
import { gridMdp, linearReward } from './gridworld'
import { featuresOf, GRID } from './irl-study'

export type GailInput = {
  readonly goal: number
  readonly theta: readonly [number, number]
  readonly rounds: number
  /** The mirror-descent step size eta. */
  readonly step: number
}

export type GailRound = {
  /** State occupancy of the policy (normalised to sum to one). */
  readonly occupancy: number[]
  /** The discriminator's reward averaged over the policy's actions in each state. */
  readonly reward: number[]
  readonly policy: number[][]
  /** Jensen–Shannon divergence between the state-action occupancies of the policy and the expert (nats). */
  readonly divergence: number
  /** The true return from the start, of the policy and as a share of the expert's. */
  readonly value: number
}

export function gailStudy(input: GailInput) {
  const features = featuresOf(input.goal)
  const trueReward = linearReward(features, input.theta)
  const truth = gridMdp(GRID, trueReward)
  const expert = softValueIteration(truth, trueReward).policy
  const run = tabularAdversarialImitation(truth, expert, { step: input.step, rounds: input.rounds })
  const rounds: GailRound[] = [...iterate(run, { maxSteps: input.rounds })].map(({ state }) => ({
    occupancy: state.occupancy,
    reward: state.policy.map((p, s) => p.reduce((acc, w, a) => acc + w * (state.reward[s]?.[a] ?? 0), 0)),
    policy: state.policy,
    divergence: state.divergence,
    value: state.value,
  }))
  return {
    expertOccupancy: occupancyMeasure(truth, expert, { normalize: true }).state,
    expertValue: policyEvaluation(truth, expert)[GRID.start] ?? 0,
    rounds,
  }
}
