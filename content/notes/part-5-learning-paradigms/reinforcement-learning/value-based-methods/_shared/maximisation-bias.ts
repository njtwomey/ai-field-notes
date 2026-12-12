/**
 * The maximisation-bias MDP of Sutton and Barto (Example 6.7, Figure 6.5), as an omai environment, and a behaviour
 * policy that acts only on the actions a state has. It stands in for a missing engine environment
 * (`maximisationBias`, see OMAI_ENGINE_GAPS.md).
 *
 * State A (0) has two actions: right (0) ends the episode with reward 0; left (1) moves to state B (1) with reward 0.
 * State B has `branches` actions, each of which ends the episode with a reward drawn from N(-0.1, 1). Every route
 * through B is worth -0.1, so right is the better action at A.
 */
import { argmaxOf } from 'omai-engine/base'
import { foldIn, type Key, normal, uniform } from 'omai-engine/random'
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

/** The number of actions available in a state. */
export const actionsAt = (state: number, branches: number) => (state === STATE_A ? 2 : branches)

/**
 * Epsilon-greedy over the first `n` entries of a Q row, with ties among the greedy actions broken uniformly at random
 * (omai's `epsilonGreedy` takes the first maximiser).
 */
export function epsilonGreedyAmong(row: ArrayLike<number>, n: number, epsilon: number, k: Key): number {
  const u = uniform(k, [3]).data
  if ((u[0] ?? 1) < epsilon) return Math.min(n - 1, Math.floor((u[1] ?? 0) * n))
  const q = Array.from({ length: n }, (_, a) => row[a] ?? 0)
  const best = q[argmaxOf(q)] ?? 0
  const ties = q.flatMap((v, a) => (v === best ? [a] : []))
  return ties[Math.min(ties.length - 1, Math.floor((u[2] ?? 0) * ties.length))] ?? 0
}

/** The key of step `t` of episode `e` in a run. */
export const stepKey = (run: Key, e: number, t: number) => foldIn(foldIn(run, e), t)
