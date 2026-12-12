/**
 * A study of advantage estimators on Sutton and Barto's random walk (omai `makeRandomWalk` with jumps of one or two
 * cells): two actions (left, right), the episode ending with −1 off the left end and +1 off the right. The policy moves
 * right with probability p in every cell, through one shared logit θ, so the policy gradient is a single number. The
 * true advantages A(s, a) = q(s, a) − v(s) and the expected visits come from omai's exact policy evaluation and
 * occupancy measure; the critic is the true value plus a fixed error per cell. Episodes are sampled with seeded omai
 * keys, every advantage estimate is omai's `gae`, and the study measures the bias and variance, per visited step, of each
 * step's contribution Â_t ∂ log π(A_t)/∂θ to the policy-gradient estimate, for a grid of λ.
 */
import { makeRandomWalk } from 'omai-engine/environments'
import { gae, mdpFromEnv, occupancyMeasure, policyEvaluation, qFromV, runEpisode } from 'omai-engine/rl'
import { Generator, type Key, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export interface AdvantageStudyInput {
  /** Cells in the chain (odd, so the walk starts in the middle). */
  readonly cells: number
  readonly pRight: number
  readonly gamma: number
  /** The standard deviation of the critic's error per cell. */
  readonly criticError: number
  readonly episodes: number
  readonly seed: number
  /** The λ values of the study. */
  readonly lambdas: readonly number[]
}

/** One sampled episode: the cells and actions visited, the rewards, and the true advantage of each step. */
export interface SampledEpisode {
  readonly cells: number[]
  readonly actions: number[]
  readonly rewards: number[]
  readonly trueAdvantage: number[]
}

export interface AdvantageStudy {
  /** v(s) and the critic's V(s), per cell. */
  readonly values: number[]
  readonly critic: number[]
  /** A(s, a) per cell, [left, right]. */
  readonly advantages: number[][]
  readonly episodes: SampledEpisode[]
  /** The true gradient E[Σ_t A(S_t, A_t) ∂ log π(A_t)/∂θ], from the expected visits. */
  readonly gradient: number
  /**
   * Per λ, averaged over visited steps: the squared bias of a step's gradient term Σ_a π(a) ∂ log π(a)/∂θ Â(s, a), the
   * variance of Â_t ∂ log π(A_t)/∂θ given the step's cell and action, and their sum.
   */
  readonly bias2: number[]
  readonly variance: number[]
  readonly mse: number[]
}

/** ∂ log π(a)/∂θ for the shared logit θ of moving right: 1 − p for right, −p for left. */
export const scoreOf = (action: number, pRight: number) => (action === 1 ? 1 - pRight : -pRight)

/** The random walk, the true values and advantages of the policy, and the critic with its fixed errors. */
export function walkModel(cells: number, pRight: number, gamma: number, criticError: number, seed: number) {
  const env = makeRandomWalk({ n: cells, jump: 2, leftReward: -1, rightReward: 1 })
  const mdp = mdpFromEnv(env, gamma)
  const policy = Array.from({ length: mdp.nStates }, () => [1 - pRight, pRight])
  const V = policyEvaluation(mdp, policy)
  const Q = qFromV(mdp, V)
  const values = V.slice(0, cells)
  const advantages = Q.slice(0, cells).map((q, s) => q.map((v) => v - V[s]))
  const noise = toFlat(new Generator(keyFromPath(seed, 0)).normal([cells]))
  const critic = values.map((v, s) => v + criticError * noise[s])
  // Expected undiscounted visits: implementations weight every visited step equally.
  const visits = occupancyMeasure(mdp, policy, { gamma: 1 }).state.slice(0, cells)
  const gradient = visits.reduce(
    (acc, n, s) =>
      acc + n * ((1 - pRight) * scoreOf(0, pRight) * advantages[s][0] + pRight * scoreOf(1, pRight) * advantages[s][1]),
    0,
  )
  return { env, values, advantages, critic, gradient }
}

/** The GAE(γ, λ) estimates of one sampled episode's advantages, with the critic V. */
export function episodeAdvantages(
  ep: SampledEpisode,
  critic: readonly number[],
  gamma: number,
  lambda: number,
): number[] {
  const T = ep.rewards.length
  const dones: number[] = ep.rewards.map((_, t) => (t === T - 1 ? 1 : 0))
  return gae(
    ep.rewards,
    ep.cells.map((s) => critic[s]),
    dones,
    0,
    gamma,
    lambda,
  ).advantages
}

/** Sample episodes, estimate every step's advantage by GAE for each λ, and measure bias and variance per λ. */
export function advantageStudy(input: AdvantageStudyInput): AdvantageStudy {
  const { cells, pRight, gamma, criticError, episodes: count, seed, lambdas } = input
  const { env, values, advantages, critic, gradient } = walkModel(cells, pRight, gamma, criticError, seed)
  const episodes: SampledEpisode[] = []
  for (let e = 0; e < count; e++) {
    const policy = (_: number, key: Key) => (toFlat(new Generator(key).uniform([1]))[0] < pRight ? 1 : 0)
    const ep = runEpisode(env, policy, keyFromPath(seed, 1, e), { maxSteps: 500 })
    const cellsVisited = ep.observations.slice(0, ep.length)
    episodes.push({
      cells: cellsVisited,
      actions: [...ep.actions],
      rewards: [...ep.rewards],
      trueAdvantage: cellsVisited.map((s, t) => advantages[s][ep.actions[t]]),
    })
  }
  // Per λ and per (cell, action): the count, mean and spread of the error Â − A. A state's gradient term weights its
  // actions' errors by π(a) ∂ log π(a)/∂θ, which sums to zero over actions, so an error shared by both actions (the
  // critic's error in V(s), which λ = 1 leaves in every estimate) cancels; only the difference between actions biases
  // the gradient. Squared bias and variance are averaged over visited steps.
  const bias2: number[] = []
  const variance: number[] = []
  const mse: number[] = []
  const policyProb = [1 - pRight, pRight]
  for (const lambda of lambdas) {
    const n = new Float64Array(cells * 2)
    const s1 = new Float64Array(cells * 2)
    const s2 = new Float64Array(cells * 2)
    for (const ep of episodes) {
      const est = episodeAdvantages(ep, critic, gamma, lambda)
      for (let t = 0; t < est.length; t++) {
        const k = ep.cells[t] * 2 + ep.actions[t]
        const err = est[t] - ep.trueAdvantage[t]
        n[k] += 1
        s1[k] += err
        s2[k] += err * err
      }
    }
    let steps = 0
    let b2 = 0
    let v = 0
    for (let s = 0; s < cells; s++) {
      const visits = n[2 * s] + n[2 * s + 1]
      if (visits === 0) continue
      let stateBias = 0
      for (let a = 0; a < 2; a++) {
        const k = 2 * s + a
        if (n[k] === 0) continue
        const mean = s1[k] / n[k]
        const score = scoreOf(a, pRight)
        stateBias += policyProb[a] * score * mean
        v += score * score * (s2[k] - n[k] * mean * mean)
      }
      b2 += visits * stateBias * stateBias
      steps += visits
    }
    bias2.push(b2 / steps)
    variance.push(v / steps)
    mse.push((b2 + v) / steps)
  }
  return { values, critic, advantages, episodes, gradient, bias2, variance, mse }
}
