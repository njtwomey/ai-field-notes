/**
 * The machine-maintenance MDP of the sub-chapter's worked examples, as an omai tabular MDP: a machine is good or worn;
 * running a good machine pays 2 and keeps it good with probability 0.8, running a worn one pays 1 and keeps it worn,
 * and a repair costs 1 and makes it good. With its values under "always run" (`policyEvaluation`) and its optimal
 * values (`valueIteration`), and the action values of both (`qFromV`).
 */
import { policyEvaluation, qFromV, tabularMdp, valueIteration } from 'omai-engine/rl'

export const MACHINE_STATES = ['good', 'worn'] as const
export const MACHINE_ACTIONS = ['run', 'repair'] as const

/** The machine MDP with discount γ (state 0 good, 1 worn; action 0 run, 1 repair). */
export function machineMdp(gamma = 0.9) {
  return tabularMdp({
    transitions: [
      [
        [0.8, 0.2],
        [1, 0],
      ],
      [
        [0, 1],
        [1, 0],
      ],
    ],
    rewards: [
      [2, -1],
      [1, -1],
    ],
    gamma,
  })
}

/** The state and action values of "always run" and the optimal ones, `[state]` and `[state][action]`. */
export function machineValues(gamma = 0.9) {
  const mdp = machineMdp(gamma)
  const vRun = policyEvaluation(mdp, [0, 0])
  const star = valueIteration(mdp, { tol: 1e-12 })
  return { vRun, qRun: qFromV(mdp, vRun), vStar: star.V, qStar: star.Q, policy: star.policy }
}
