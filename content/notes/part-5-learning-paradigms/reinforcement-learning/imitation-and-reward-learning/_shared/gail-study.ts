/**
 * Adversarial imitation on the feature grid with exact occupancy measures: the expert is soft-optimal under the true
 * reward (omai `softValueIteration`); each round the discriminator is set to its optimum for the current occupancies
 * (omai `occupancyMeasure`), D(s, a) = rho_E / (rho_E + rho_pi), the policy is rewarded with -log(1 - D(s, a)), and one
 * mirror-descent step moves it towards that reward's advantages, pi <- pi exp(eta A) normalised, with A from omai's
 * `policyEvaluation` and `qFromV`. A tabular stand-in for GAIL's discriminator network and TRPO or PPO step.
 */
import { softValueIteration } from 'omai-engine/agents'
import { occupancyMeasure, policyEvaluation, qFromV, tabularMdp } from 'omai-engine/rl'
import { gridMdp, linearReward } from './gridworld'
import { featuresOf, GRID } from './irl-study'

/** Added to both occupancies so that D stays strictly inside (0, 1). */
const SMOOTH = 1e-4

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

const js = (p: readonly number[], q: readonly number[]) =>
  p.reduce((acc, pi, i) => {
    const qi = q[i] ?? 0
    const m = (pi + qi) / 2
    return acc + (pi > 0 ? 0.5 * pi * Math.log(pi / m) : 0) + (qi > 0 ? 0.5 * qi * Math.log(qi / m) : 0)
  }, 0)

export function gailStudy(input: GailInput) {
  const features = featuresOf(input.goal)
  const trueReward = linearReward(features, input.theta)
  const truth = gridMdp(GRID, trueReward)
  const expert = softValueIteration(truth, trueReward).policy
  const expertOcc = occupancyMeasure(truth, expert, { normalize: true })
  const rhoE = expertOcc.stateAction.flat()
  const startValue = (policy: readonly (readonly number[])[]) => policyEvaluation(truth, policy)[GRID.start] ?? 0
  const nS = truth.nStates
  const nA = truth.nActions
  let policy = Array.from({ length: nS }, () => new Array<number>(nA).fill(1 / nA))
  const rounds: GailRound[] = []
  for (let r = 0; r <= input.rounds; r++) {
    const occ = occupancyMeasure(truth, policy, { normalize: true })
    const rhoP = occ.stateAction.flat()
    // The optimal discriminator for these occupancies and its reward -log(1 - D).
    const cost = rhoE.map((e, i) => {
      const d = (e + SMOOTH) / (e + (rhoP[i] ?? 0) + 2 * SMOOTH)
      return -Math.log(1 - d)
    })
    rounds.push({
      occupancy: occ.state,
      reward: policy.map((p, s) => p.reduce((acc, w, a) => acc + w * (cost[s * nA + a] ?? 0), 0)),
      policy: policy.map((p) => [...p]),
      divergence: js(rhoP, rhoE),
      value: startValue(policy),
    })
    if (r === input.rounds) break
    // One mirror-descent step on the discriminator's reward.
    const mdp = tabularMdp({
      transitions: Array.from({ length: nS }, (_, s) =>
        Array.from({ length: nA }, (_, a) =>
          Array.from(truth.transitions.subarray((s * nA + a) * nS, (s * nA + a + 1) * nS)),
        ),
      ),
      rewards: Array.from({ length: nS }, (_, s) => Array.from({ length: nA }, (_, a) => cost[s * nA + a] ?? 0)),
      initial: Array.from(truth.initial),
      gamma: truth.gamma,
    })
    const V = policyEvaluation(mdp, policy)
    const Q = qFromV(mdp, V)
    policy = policy.map((p, s) => {
      const w = p.map((x, a) => x * Math.exp(input.step * ((Q[s]?.[a] ?? 0) - (V[s] ?? 0))))
      const z = w.reduce((acc, x) => acc + x, 0)
      return w.map((x) => x / z)
    })
  }
  return { expertOccupancy: expertOcc.state, expertValue: startValue(expert), rounds }
}
