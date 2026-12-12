/**
 * Baird's counterexample (Baird 1995; Sutton and Barto, Example 11.1) with omai's environment
 * (`makeBairdCounterexample`, its features, policies, initial weights and discount) and linear learners: off-policy
 * semi-gradient TD(0) (`semiGradientTd` with the target policy, importance-weighted), on-policy semi-gradient TD(0)
 * (the behaviour evaluated by itself) and the gradient-TD method TDC (`gradientTd`). Every reward is 0, so every true
 * value is 0; the value error is the root-mean-squared value over the seven states, which the behaviour visits
 * equally often. The transitions come from the engine's training loop (`trainingAlgorithm`, stepped with `iterate`).
 */
import { featureValue, gradientTd, type LinearTdState, matrixFeatures, semiGradientTd } from 'omai-engine/agents'
import {
  BAIRD_BEHAVIOUR,
  BAIRD_FEATURES,
  BAIRD_GAMMA,
  BAIRD_INITIAL_WEIGHTS,
  BAIRD_TARGET,
  makeBairdCounterexample,
} from 'omai-engine/environments'
import { keyFromPath } from 'omai-engine/random'
import { type Agent, trainingAlgorithm } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'

export type BairdMethod = 'off-policy' | 'on-policy' | 'tdc'

export type BairdRun = {
  /** The steps at which the weights were kept. */
  readonly steps: number[]
  /** The eight weights at those steps, `[weight][kept step]`. */
  readonly weights: number[][]
  /** The root-mean-squared value error at those steps. */
  readonly error: number[]
}

const features = matrixFeatures(BAIRD_FEATURES)
const rows = BAIRD_FEATURES.map((f) => ({ indices: f.map((_, j) => j), values: [...f] }))

/** The root-mean-squared value over the seven states (all true values are 0). */
export function valueError(w: ArrayLike<number>): number {
  return Math.sqrt(rows.reduce((total, f) => total + featureValue(w, f) ** 2, 0) / rows.length)
}

/**
 * One run of a method for `steps` transitions with step size `alpha`, keeping about `keep` snapshots. TDC's second
 * weight vector uses step size `beta`; above about 0.08 it is itself unstable on this problem (importance ratios up
 * to 7 and feature norms up to √5).
 */
export function bairdRun(
  method: BairdMethod,
  alpha: number,
  steps: number,
  seed: number,
  keep = 400,
  beta = 0.05,
): BairdRun {
  const env = makeBairdCounterexample()
  const base = {
    features,
    alpha,
    gamma: BAIRD_GAMMA,
    initialWeights: BAIRD_INITIAL_WEIGHTS,
    behaviour: () => BAIRD_BEHAVIOUR,
  }
  const agent: Agent<LinearTdState, number, number> =
    method === 'off-policy'
      ? semiGradientTd(env, { ...base, target: () => BAIRD_TARGET })
      : method === 'on-policy'
        ? semiGradientTd(env, base)
        : gradientTd(env, { ...base, target: () => BAIRD_TARGET, beta })
  const every = Math.max(1, Math.ceil(steps / keep))
  const out: BairdRun = { steps: [], weights: BAIRD_INITIAL_WEIGHTS.map(() => []), error: [] }
  const training = trainingAlgorithm(env, agent, { checkpoints: false })
  for (const { t, state } of iterate(training, { key: keyFromPath(seed, 0), maxSteps: steps })) {
    if (t % every !== 0 && t !== steps) continue
    out.steps.push(t)
    state.agent.w.forEach((x, j) => out.weights[j].push(x))
    out.error.push(valueError(state.agent.w))
  }
  return out
}
