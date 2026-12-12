/**
 * Generalised policy iteration on a tabular MDP, one step at a time: from the values V₀ = 0 and a starting policy,
 * each round makes the policy greedy with respect to the current values (keeping the current action when it is among
 * the maximisers) and then applies m sweeps of that policy's Bellman expectation backup, warm-started from the current
 * values. This is modified policy iteration (Puterman and Shin 1978): m = 1 is value iteration and m → ∞ is policy
 * iteration. Composed from omai's `policyEvaluationAlgorithm` (warm-started with `init` at the current values and
 * stepped with `iterate`), `qFromV` and `valueIteration` (the optimal values the frames are measured against).
 */
import { policyEvaluationAlgorithm, qFromV, type TabularMdp, valueIteration } from 'omai-engine/rl'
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
  /** Stop once the policy is stable and a sweep changes no value by more than this (default 1e-6). */
  readonly tol?: number
}

const TIE = 1e-9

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

  let V: Float64Array = new Float64Array(n)
  let policy = Array.from({ length: n }, (_, s) => options.start?.[s] ?? 0)
  const frames: GpiFrame[] = []
  const push = (
    phase: GpiFrame['phase'],
    extra: { sweeps: number; round: number; changed: number; sweepInRound: number },
  ) => frames.push({ phase, V, policy: shown(policy), error: error(V), wrong: wrong(policy), ...extra })
  push('start', { sweeps: 0, round: 0, changed: 0, sweepInRound: 0 })

  let sweeps = 0
  let round = 0
  while (sweeps < maxSweeps) {
    // Improvement: greedy with respect to V, keeping the current action when it is a maximiser.
    const Q = qFromV(mdp, Array.from(V))
    let changed = 0
    policy = policy.map((current, s) => {
      if (!active[s]) return current
      const q = Q[s]
      const best = Math.max(...q)
      if (q[current] >= best - TIE * Math.max(1, Math.abs(best))) return current
      changed += 1
      return q.findIndex((x) => x >= best - TIE * Math.max(1, Math.abs(best)))
    })
    round += 1
    push('improve', { sweeps, round, changed, sweepInRound: 0 })
    // Evaluation: m sweeps of the new policy's backup, from the current values.
    const evaluation = policyEvaluationAlgorithm(mdp, policy, { tol: 0, init: V })
    let delta = Infinity
    for (const { t, state } of iterate(evaluation, { maxSteps: Math.min(m, maxSweeps - sweeps) })) {
      if (t === 0) continue
      V = state.V
      delta = state.delta
      sweeps += 1
      push('evaluate', { sweeps, round, changed: 0, sweepInRound: t })
    }
    if (changed === 0 && delta < tol) break
  }
  return { frames, optimal }
}
