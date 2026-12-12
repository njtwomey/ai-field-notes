/**
 * Generalised policy iteration on a tabular MDP, one step at a time: from the values V₀ = 0 and a starting policy,
 * each round makes the policy greedy with respect to the current values (keeping the current action when it is among
 * the maximisers) and then applies m sweeps of that policy's Bellman expectation backup, warm-started from the current
 * values. This is modified policy iteration (Puterman and Shin 1978, omai `modifiedPolicyIterationAlgorithm`, stepped
 * with `iterate`): m = 1 is value iteration and m → ∞ is policy iteration. The frames add the error against the optimal
 * values (omai `valueIteration`) and the count of states whose action is not optimal.
 */
import { modifiedPolicyIterationAlgorithm, type TabularMdp, valueIteration } from 'omai-engine/rl'
import { iterate } from 'omai-engine/trace'

/** One frame of the walk: the start, an improvement or one evaluation sweep. */
export type GpiFrame = {
  readonly phase: 'start' | 'improve' | 'evaluate'
  readonly V: Float64Array
  /** The action of each state (−1 where the state has no actions). */
  readonly policy: Int32Array
  /** Evaluation sweeps made so far. */
  readonly sweeps: number
  /** Improvements made so far. */
  readonly round: number
  /** Actions the improvement changed (improvement frames; 0 otherwise). */
  readonly changed: number
  /** The sweep within the current round, 1 to m (evaluation frames; 0 otherwise). */
  readonly sweepInRound: number
  /** ‖V − v_*‖∞ over the states with actions. */
  readonly error: number
  /** States whose action is not optimal (not a maximiser of q_*). */
  readonly wrong: number
}

export type GpiOptions = {
  /** Evaluation sweeps per improvement, m ≥ 1. */
  readonly sweepsPerImprovement: number
  /** The policy to start from (default action 0 everywhere). */
  readonly start?: readonly number[]
  /** 1 where a state has actions; states without (terminals, walls) keep the value 0 and the action −1. */
  readonly active: ArrayLike<number>
  /** Stop after this many evaluation sweeps (default 150). */
  readonly maxSweeps?: number
  /**
   * Stop at an improvement that changes no action when the sweep before it changed no value by more than this
   * (default 1e-6).
   */
  readonly tol?: number
}

/** The walk of generalised policy iteration, frame by frame, and the optimal values it is measured against. */
export function gpiTrace(mdp: TabularMdp, options: GpiOptions): { frames: GpiFrame[]; optimal: Float64Array } {
  const m = Math.max(1, Math.round(options.sweepsPerImprovement))
  const maxSweeps = options.maxSweeps ?? 150
  const tol = options.tol ?? 1e-6
  const n = mdp.nStates
  const active = Array.from({ length: n }, (_, s) => options.active[s] === 1)
  const star = valueIteration(mdp, { tol: 1e-12 })
  const optimal = Float64Array.from(star.V)
  const qStar = star.Q
  const error = (V: ArrayLike<number>) =>
    active.reduce((e, on, s) => (on ? Math.max(e, Math.abs(V[s] - optimal[s])) : e), 0)
  const wrong = (policy: ArrayLike<number>) =>
    active.reduce((c, on, s) => {
      if (!on) return c
      const best = Math.max(...qStar[s])
      return qStar[s][policy[s]] < best - 1e-6 * Math.max(1, Math.abs(best)) ? c + 1 : c
    }, 0)
  const shown = (policy: readonly number[]) => Int32Array.from(policy, (a, s) => (active[s] ? a : -1))

  const start = Array.from({ length: n }, (_, s) => options.start?.[s] ?? 0)
  const frames: GpiFrame[] = []
  let sweeps = 0
  let round = 0
  const mpi = modifiedPolicyIterationAlgorithm(mdp, { m, policy: start, tol })
  // At most m + 1 steps per round, so this bound never binds before maxSweeps does.
  for (const { t, state } of iterate(mpi, { maxSteps: (m + 1) * maxSweeps + 1 })) {
    const V = Float64Array.from(state.V)
    const frame = { V, policy: shown(state.policy), error: error(V), wrong: wrong(state.policy) }
    if (t === 0) frames.push({ ...frame, phase: 'start', sweeps, round, changed: 0, sweepInRound: 0 })
    else if (state.phase === 'improve') {
      round += 1
      frames.push({ ...frame, phase: 'improve', sweeps, round, changed: state.changed, sweepInRound: 0 })
    } else {
      sweeps += 1
      frames.push({ ...frame, phase: 'evaluate', sweeps, round, changed: 0, sweepInRound: state.sweeps })
      if (sweeps >= maxSweeps) break
    }
  }
  return { frames, optimal }
}
