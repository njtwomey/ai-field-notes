/**
 * The online Newton step study of the figure, run in the stage worker: online least squares on the unit ball (losses
 * 1/8-exp-concave), the engine's `onlineNewtonStep` at the chosen gamma and epsilon and at the theoretical values,
 * beside its `onlineGradientDescent` with the anytime steps D / (G sqrt t), each run by `runOnline`.
 */
import { onlineGradientDescent, onlineNewtonStep } from 'omai-engine/optim'
import { regressionStream, regretTrace } from '../_shared/online'

export interface OnsInput {
  readonly dim: number
  readonly rounds: number
  readonly noise: number
  readonly gamma: number
  readonly epsilon: number
  readonly seed: number
}

export interface OnsResult {
  readonly onsRegret: number[]
  readonly theoryRegret: number[]
  readonly ogdRegret: number[]
  readonly comparatorNorm: number
}

/** Diameter of the unit ball, gradient bound and exp-concavity of the squared loss with |<w, x> - y| <= 2. */
const D = 2
const G = 4
const ALPHA = 1 / 8
/** Hazan, Agarwal and Kale's parameters: gamma = (1/2) min(1 / (4 G D), alpha), epsilon = 1 / (gamma^2 D^2). */
const THEORY_GAMMA = 0.5 * Math.min(1 / (4 * G * D), ALPHA)
const THEORY_EPSILON = 1 / (THEORY_GAMMA * THEORY_GAMMA * D * D)

/** Runs the three learners on one stream. */
export function onsStudy(input: OnsInput): OnsResult {
  const stream = regressionStream({ dim: input.dim, rounds: input.rounds, noise: input.noise, seed: input.seed })
  const ons = regretTrace(
    onlineNewtonStep({ gamma: input.gamma, epsilon: input.epsilon, radius: 1 }),
    stream.losses,
    input.dim,
    stream.comparator,
  )
  const theory = regretTrace(
    onlineNewtonStep({ gamma: THEORY_GAMMA, epsilon: THEORY_EPSILON, radius: 1 }),
    stream.losses,
    input.dim,
    stream.comparator,
  )
  const ogd = regretTrace(
    onlineGradientDescent({ learningRate: (t) => D / (G * Math.sqrt(t)), radius: 1 }),
    stream.losses,
    input.dim,
    stream.comparator,
  )
  return {
    onsRegret: ons.regret,
    theoryRegret: theory.regret,
    ogdRegret: ogd.regret,
    comparatorNorm: Math.hypot(...stream.comparator),
  }
}
