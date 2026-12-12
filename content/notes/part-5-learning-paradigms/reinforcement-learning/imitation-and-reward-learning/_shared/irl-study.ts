/**
 * The inverse-RL study: an expert acting soft-optimally (omai `softValueIteration`) under a reward that is linear in two
 * cell features (goal, mud) on the 5 x 5 feature grid, its sampled demonstrations (`sampleTrajectories`), and omai's
 * maximum-entropy IRL (`maxEntIrlAlgorithm`) run on them, every iterate kept for the player.
 */
import { maxEntIrlAlgorithm, softValueIteration } from 'omai-engine/agents'
import { iterate } from 'omai-engine/trace'
import { gridMdp, type GridSpec, linearReward, sampleTrajectories } from './gridworld'

export const GRID: GridSpec = { width: 5, height: 5, slip: 0.1, gamma: 0.9, start: 0 }
/** The mud cells: x = 1 to 3 on the second and third rows. */
export const MUD = [6, 7, 8, 11, 12, 13]
/** Steps per demonstration. */
export const DEMO_LENGTH = 40

/** Features per cell: [is the goal, is mud]. */
export const featuresOf = (goal: number) =>
  Array.from({ length: GRID.width * GRID.height }, (_, s) => [s === goal ? 1 : 0, MUD.includes(s) ? 1 : 0])

export type IrlInput = {
  readonly goal: number
  /** The true weights of the goal and mud features. */
  readonly theta: readonly [number, number]
  readonly demos: number
  readonly rate: number
  readonly iterations: number
  readonly seed: number
}

export type IrlIterate = {
  readonly theta: readonly number[]
  readonly reward: readonly number[]
  readonly policy: readonly (readonly number[])[]
  readonly gap: number
}

export function irlStudy(input: IrlInput) {
  const features = featuresOf(input.goal)
  const reward = linearReward(features, input.theta)
  const mdp = gridMdp(GRID, reward)
  const expert = softValueIteration(mdp, reward).policy
  const demos = sampleTrajectories(GRID, expert, input.demos, DEMO_LENGTH, input.seed)
  const iterates: IrlIterate[] = Array.from(
    iterate(maxEntIrlAlgorithm(mdp, demos, { features, learningRate: input.rate }), { maxSteps: input.iterations }),
    ({ state }) => ({ theta: state.theta, reward: state.reward, policy: state.policy, gap: state.gradientNorm }),
  )
  return { reward, expert, demos, iterates }
}
