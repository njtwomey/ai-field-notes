/**
 * Planning on the site's grid models with omai-engine: an aifn grid environment's tabular model (its `outcomes`,
 * terminal flags and terminal values, read as plain arrays) becomes an omai `TabularMdp` (`mdpFromModel`), solved by
 * omai's value iteration and policy iteration and read back in the grid's state indices.
 *
 * The aifn models give a terminal state a fixed value `terminalValue` that a backup discounts on arrival
 * (r + γ V(s')). omai's MDPs end an episode with the outcome's reward and no future value, so an arrival at a
 * terminal state is given the reward r + γ terminalValue(s') and the terminal states (and walls) no actions. The
 * values then agree with aifn's at every active state, and the value tables shown put the terminal values back at the
 * terminal states.
 */
import { mdpFromModel, type TabularMdp } from 'omai-engine/rl'

/** The tables of a grid environment's model that the planners read (an aifn `TabularModel`, structurally). */
export type GridModel = {
  readonly states: number
  readonly actions: number
  /** `outcomes[s * actions + a]`: next state, probability and reward of action a in state s; empty at terminals. */
  readonly outcomes: readonly (readonly { readonly p: number; readonly next: number; readonly reward: number }[])[]
  /** 1 where no action is taken (terminals and walls). */
  readonly terminal: ArrayLike<number>
  /** The fixed value of each terminal state. */
  readonly terminalValue: ArrayLike<number>
  readonly gamma: number
}

/** The model as an omai tabular MDP, its states and actions the grid's indices. */
export function omaiMdp(m: GridModel): TabularMdp {
  const indices = (n: number) => Array.from({ length: n }, (_, i) => i)
  return mdpFromModel(
    {
      states: indices(m.states),
      actions: indices(m.actions),
      stateIndex: (s: number) => s,
      actionIndex: (a: number) => a,
      initial: [{ probability: 1, state: 0 }],
      transitions: (s: number, a: number) =>
        (m.outcomes[s * m.actions + a] ?? []).map(({ p, next, reward }) => {
          const end = m.terminal[next] === 1
          return {
            probability: p,
            state: next,
            reward: end ? reward + m.gamma * m.terminalValue[next] : reward,
            terminated: end,
          }
        }),
    },
    m.gamma,
  )
}

/** A value table in the grid's convention: the terminal value at each terminal state. */
export function withTerminalValues(m: GridModel, V: ArrayLike<number>): Float64Array {
  return Float64Array.from(V, (v, s) => (m.terminal[s] === 1 ? m.terminalValue[s] : v))
}

/**
 * The greedy action of each active state from omai's `qFromV` rows, the lowest action within 1e-9 of the best (as the
 * aifn planners break ties, so rounding noise between equal actions does not turn an arrow), −1 at terminals and walls.
 * With `ties`, also −1 where every action is within 1e-9 of the first (no preference yet).
 */
export function greedyActions(m: GridModel, Q: readonly (readonly number[])[], ties = false): Int32Array {
  return Int32Array.from(Q, (q, s) => {
    if (m.terminal[s] === 1) return -1
    const best = Math.max(...q)
    const tol = 1e-9 * Math.max(1, Math.abs(best))
    if (ties && q.every((v) => Math.abs(v - q[0]) <= tol)) return -1
    return q.findIndex((v) => v >= best - 1e-9)
  })
}
