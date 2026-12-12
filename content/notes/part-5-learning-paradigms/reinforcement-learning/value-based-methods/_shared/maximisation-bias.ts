/**
 * The maximisation-bias MDP of Sutton and Barto (Example 6.7, Figure 6.5), as an omai environment, and the actions
 * each state has (for omai `epsilonGreedy`'s `legal`). It stands in for a missing engine environment
 * (`maximisationBias`, see OMAI_ENGINE_GAPS.md).
 *
 * State A (0) has two actions: right (0) ends the episode with reward 0; left (1) moves to state B (1) with reward 0.
 * State B has `branches` actions, each of which ends the episode with a reward drawn from N(-0.1, 1). Every route
 * through B is worth -0.1, so right is the better action at A.
 */
import { foldIn, type Key, normal } from 'omai-engine/random'
import type { Env } from 'omai-engine/rl'
import { scene } from 'omai-engine/scene'
import { discrete } from 'omai-engine/space'

export const STATE_A = 0
export const STATE_B = 1
export const RIGHT = 0
export const LEFT = 1
/** The mean reward of every action at B; the true value of left at A. */
export const B_MEAN = -0.1

/**
 * The environment with `branches` actions at B (at least 2). The action space has `branches` actions so that the
 * engine's tabular agents keep a full row for B; at A only right (0) and left (1) exist, and any other action is
 * treated as right.
 */
export function maximisationBiasMdp(branches: number): Env<number, number, number> {
  const nActions = Math.max(2, branches)
  const end = (reward: number) => ({
    state: STATE_A,
    observation: STATE_A,
    reward,
    terminated: true,
    truncated: false,
    info: {},
  })
  return {
    spec: { id: 'MaximisationBias-v0', description: 'Sutton and Barto, Example 6.7' },
    observationSpace: discrete(2),
    actionSpace: discrete(nActions),
    reset: () => ({ state: STATE_A, observation: STATE_A, info: {} }),
    step: (state, action, k) => {
      if (state === STATE_A) {
        return action === LEFT
          ? { state: STATE_B, observation: STATE_B, reward: 0, terminated: false, truncated: false, info: {} }
          : end(0)
      }
      return end(B_MEAN + (normal(k, []).data[0] ?? 0))
    },
    render: () => scene(1, 1, []),
  }
}

/** The actions available in a state: right and left at A, the `branches` actions at B. */
export const actionsAt = (state: number, branches: number): number[] =>
  Array.from({ length: state === STATE_A ? 2 : branches }, (_, a) => a)

/** The key of step `t` of episode `e` in a run. */
export const stepKey = (run: Key, e: number, t: number) => foldIn(foldIn(run, e), t)
