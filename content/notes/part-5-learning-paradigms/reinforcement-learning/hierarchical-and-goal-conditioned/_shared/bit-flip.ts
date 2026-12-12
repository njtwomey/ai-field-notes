/**
 * The bit-flipping task of Andrychowicz et al. (2017) and a hindsight experience replay study on it. The state is n
 * bits, the goal another n bits drawn at reset, each action flips one bit, the reward is -1 per step until the bits
 * equal the goal (reward 0, end of episode), and an episode is cut off after n steps (omai `makeBitFlipping`). The
 * agent is omai `goalConditionedQ` (Q-learning on a linear value of the state and the goal, relabelling each finished
 * episode with `relabelEpisode`) with features that pair each action's bit with the same bit of the goal.
 */
import { type ActionFeatureMap, goalConditionedQ, type HerStrategy } from 'omai-engine/agents'
import { makeBitFlipping } from 'omai-engine/environments'
import { trainAgent } from 'omai-engine/rl'

/**
 * Features of (bits, goal, action): one indicator out of four per action, for the pair (bit a, goal bit a). The value
 * of flipping bit a can then depend on whether that bit already matches the goal, for every goal at once.
 */
export function bitFeatures(n: number): ActionFeatureMap<readonly number[]> {
  return {
    size: 4 * n,
    features: (o, a) => ({ indices: [a * 4 + (o[a] ?? 0) * 2 + (o[n + a] ?? 0)] }),
  }
}

export type HerShown = Exclude<HerStrategy, 'episode'>
export const STRATEGIES: readonly HerShown[] = ['none', 'final', 'future']
export const GAMMA = 0.9
export const EPSILON = 0.05

export type HerInput = {
  readonly n: number
  readonly episodes: number
  readonly alpha: number
  readonly runs: number
  readonly seed: number
}

export type HerStudy = {
  /** Fraction of runs that reached the goal, per training episode. */
  readonly success: Record<HerShown, number[]>
  /** Learnt weights of the first run, w[a * 4 + 2 * bit + goal bit]. */
  readonly weights: Record<HerShown, number[]>
}

/** Every relabelling strategy, `runs` training runs each. */
export function herStudy(input: HerInput, progress: (fraction: number) => void = () => {}): HerStudy {
  const env = makeBitFlipping({ n: input.n })
  const features = bitFeatures(input.n)
  const success = {} as Record<HerShown, number[]>
  const weights = {} as Record<HerShown, number[]>
  STRATEGIES.forEach((strategy, si) => {
    const total = new Array<number>(input.episodes).fill(0)
    for (let r = 0; r < input.runs; r++) {
      const agent = goalConditionedQ(env, {
        features,
        nActions: input.n,
        alpha: input.alpha,
        gamma: GAMMA,
        epsilon: EPSILON,
        her: { strategy, k: 4 },
      })
      const result = trainAgent(env, agent, {
        episodes: input.episodes,
        seed: input.seed * 1000 + r,
        checkpoints: false,
      })
      result.returns.forEach((ret, e) => {
        // Every step pays -1 except the one that reaches the goal.
        if (ret > -(result.lengths[e] ?? 0)) total[e] = (total[e] ?? 0) + 1
      })
      if (r === 0) weights[strategy] = Array.from(result.agent.w)
      progress((si * input.runs + r + 1) / (STRATEGIES.length * input.runs))
    }
    success[strategy] = total.map((c) => c / input.runs)
  })
  return { success, weights }
}
