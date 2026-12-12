/**
 * Credit assignment with a shared reward, for the centralised-training note. Each of n agents chooses action 1 with
 * probability p (a logistic policy with logit theta) and the team receives r = (number of agents choosing 1) + noise
 * of standard deviation sigma. Agent 1 estimates its policy gradient dJ/dtheta_1 = p (1 - p) from a batch of B joint
 * actions with one of three signals: the team reward, the team reward minus its mean (a baseline an independent learner
 * can learn), or the counterfactual advantage A_1 = Q(a) - sum_b pi_1(b) Q(b, a_{-1}) of an exact centralised critic
 * (COMA's baseline), which here equals a_1 - p.
 */
import { Generator, keyFromPath } from 'omai-engine/random'

/** The gradient signals compared. */
export type Signal = 'reward' | 'baseline' | 'counterfactual'

/** Input of {@link gradientSamples}. */
export interface GradientInput {
  readonly agents: number
  readonly p: number
  readonly noise: number
  readonly batch: number
  readonly draws: number
  readonly seed: number
}

/** `draws` batch estimates of agent 1's gradient for each signal. */
export type GradientSamples = Record<Signal, number[]>

/**
 * Seeded batch estimates of agent 1's policy gradient under each signal (the same joint actions for all three).
 *
 * @param input - Agents, probability of action 1, reward noise, batch size, number of batches and seed.
 * @returns The estimates.
 */
export function gradientSamples(input: GradientInput): GradientSamples {
  const { agents: n, p, noise, batch: B, draws, seed } = input
  const gen = new Generator(keyFromPath(seed, n, B))
  const u = gen.uniform([draws, B, n]).data
  const e = gen.normal([draws, B], 0, 1).data
  const mean = n * p
  const out: GradientSamples = { reward: [], baseline: [], counterfactual: [] }
  for (let d = 0; d < draws; d++) {
    let g0 = 0
    let g1 = 0
    let g2 = 0
    for (let b = 0; b < B; b++) {
      const at = (d * B + b) * n
      let count = 0
      for (let j = 0; j < n; j++) count += (u[at + j] ?? 1) < p ? 1 : 0
      const s = ((u[at] ?? 1) < p ? 1 : 0) - p
      const r = count + noise * (e[d * B + b] ?? 0)
      g0 += r * s
      g1 += (r - mean) * s
      g2 += s * s
    }
    out.reward.push(g0 / B)
    out.baseline.push(g1 / B)
    out.counterfactual.push(g2 / B)
  }
  return out
}

/**
 * Exact variance of a batch estimate of agent 1's gradient under each signal, with v = p (1 - p):
 * counterfactual v (1 - 4v); baseline v (1 - 4v) + (n - 1) v^2 + sigma^2 v; reward the baseline's plus
 * (np)^2 v + 2 np v (1 - 2p). Each is divided by the batch size.
 */
export function gradientVariance(n: number, p: number, sigma: number, batch = 1): Record<Signal, number> {
  const v = p * (1 - p)
  const counterfactual = v * (1 - 4 * v)
  const baseline = counterfactual + (n - 1) * v * v + sigma * sigma * v
  const mu = n * p
  const reward = baseline + mu * mu * v + 2 * mu * v * (1 - 2 * p)
  return { reward: reward / batch, baseline: baseline / batch, counterfactual: counterfactual / batch }
}

/** The true gradient p (1 - p) of the expected team reward with respect to agent 1's logit. */
export const trueGradient = (p: number): number => p * (1 - p)
