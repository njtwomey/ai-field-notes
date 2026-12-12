/**
 * The figure of the note on off-policy evaluation in reinforcement learning, in the site's stage worker. A five-state
 * chain (states 0 to 4, start 3): action 1 moves right and action 0 moves left, each slipping the other way with
 * probability 0.2, and reaching state 4 pays 1. The behaviour policy picks each action with probability 0.5; the
 * evaluation policy picks action 1 with probability `p`. Each repeat logs `n` trajectories of 30 steps and estimates
 * the value of every horizon T = 1 … 30 from their first T steps with trajectory importance sampling, per-decision
 * importance sampling, per-decision weighted importance sampling, the doubly robust estimator and fitted Q evaluation.
 * The sequential estimators are the bandit estimators of omai (`ips`, `snips`, `doublyRobust`) applied one decision
 * at a time: the action history up to a step plays the role of the bandit action. The true values come from omai's
 * policy evaluation of the chain, and the doubly robust model from omai's tabular fitted Q evaluation (or the exact
 * action values), both iterated one step of horizon at a time.
 */
import {
  doublyRobust,
  ips,
  type LoggedBandit,
  policyEvaluationAlgorithm,
  qFromV,
  snips,
  tabularFqeAlgorithm,
  tabularMdp,
  type Transition,
} from 'omai-engine/rl'
import { Generator, keyFromPath } from 'omai-engine/random'
import { iterate } from 'omai-engine/trace'

export const HORIZON = 30
const STATES = 5
const START = 3
const GOAL = 4
const SLIP = 0.2
/** The behaviour policy's probability of each action. */
const BEHAVIOUR = 0.5

export type DrModel = 'fitted' | 'exact'

export interface OpeHorizonInput {
  /** The evaluation policy's probability of action 1 (moving right). */
  readonly p: number
  /** Trajectories per logged dataset. */
  readonly n: number
  /** Logged datasets (repeats) the error is averaged over. */
  readonly repeats: number
  /** The action-value model of the doubly robust estimator. */
  readonly model: DrModel
  readonly seed: number
}

export const ESTIMATORS = ['is', 'pdis', 'wis', 'dr', 'fqe'] as const
export type Estimator = (typeof ESTIMATORS)[number]

export interface OpeHorizonResult {
  readonly input: OpeHorizonInput
  /** Horizons 1 … HORIZON. */
  readonly T: number[]
  /** The evaluation policy's true value at each horizon. */
  readonly truth: number[]
  /** Root mean squared error over the repeats, per estimator and horizon. */
  readonly rmse: Record<Estimator, number[]>
  /** Mean estimate minus the truth, per estimator and horizon. */
  readonly bias: Record<Estimator, number[]>
}

const move = (s: number, a: number, slip: boolean) =>
  (a === 1) !== slip ? Math.min(s + 1, STATES - 1) : Math.max(s - 1, 0)

/** The chain as an omai tabular MDP (rewards on arrival at the goal, no discount). */
function chain() {
  const transitions = Array.from({ length: STATES }, (_, s) =>
    [0, 1].map((a) => {
      const row = new Array<number>(STATES).fill(0)
      row[move(s, a, false)]! += 1 - SLIP
      row[move(s, a, true)]! += SLIP
      return row
    }),
  )
  const rewards = Array.from({ length: STATES }, () =>
    [0, 1].map(() => Array.from({ length: STATES }, (_, s2) => (s2 === GOAL ? 1 : 0))),
  )
  const initial = Array.from({ length: STATES }, (_, s) => (s === START ? 1 : 0))
  return tabularMdp({ transitions, rewards, initial, gamma: 1 })
}

const zeros = () =>
  Object.fromEntries(ESTIMATORS.map((e) => [e, new Array<number>(HORIZON).fill(0)])) as Record<Estimator, number[]>

export function opeHorizonStudy(inp: OpeHorizonInput, progress: (fraction: number) => void): OpeHorizonResult {
  const { p, n, repeats, model, seed } = inp
  const mdp = chain()
  const target = [1 - p, p]
  const piE = Array.from({ length: STATES }, () => target)
  const pe = (a: number) => target[a] ?? 0
  // Finite-horizon values: k synchronous sweeps of policy evaluation from V = 0 give the k-step values.
  const V = Array.from(iterate(policyEvaluationAlgorithm(mdp, piE, { tol: 0 }), { maxSteps: HORIZON }), (x) =>
    Array.from(x.state.V),
  )
  const truth = Array.from({ length: HORIZON }, (_, T) => V[T + 1]?.[START] ?? 0)
  // Exact action values with k steps to go: Q_k = r + P V_{k-1}.
  const exactQ = V.map((v, k) => (k === 0 ? [] : qFromV(mdp, V[k - 1] ?? v)))
  const sq = zeros()
  const sum = zeros()
  for (let r = 0; r < repeats; r++) {
    const g = new Generator(keyFromPath(seed, r))
    const u = g.uniform([n * HORIZON * 2]).data
    const S: number[][] = []
    const A: number[][] = []
    const R: number[][] = []
    const transitions: Transition<number, number>[] = []
    for (let i = 0; i < n; i++) {
      let s = START
      const si: number[] = []
      const ai: number[] = []
      const ri: number[] = []
      for (let t = 0; t < HORIZON; t++) {
        const j = 2 * (i * HORIZON + t)
        const a = (u[j] ?? 0) < BEHAVIOUR ? 1 : 0
        const s2 = move(s, a, (u[j + 1] ?? 0) < SLIP)
        const rew = s2 === GOAL ? 1 : 0
        si.push(s)
        ai.push(a)
        ri.push(rew)
        transitions.push({
          observation: s,
          action: a,
          reward: rew,
          nextObservation: s2,
          terminated: false,
          truncated: false,
        })
        s = s2
      }
      S.push(si)
      A.push(ai)
      R.push(ri)
    }
    // Q-hat with k steps to go: k iterations of fitted Q evaluation from Q = 0 on this dataset.
    const fittedQ =
      model === 'fitted'
        ? Array.from(
            iterate(tabularFqeAlgorithm(transitions, piE, { nStates: STATES, nActions: 2, gamma: 1, tol: 0 }), {
              maxSteps: HORIZON,
            }),
            (x) => Array.from({ length: STATES }, (_, s) => [x.state.Q[2 * s] ?? 0, x.state.Q[2 * s + 1] ?? 0]),
          )
        : []
    const qAt = (k: number, s: number, a: number) =>
      model === 'fitted' ? (fittedQ[k]?.[s]?.[a] ?? 0) : (exactQ[k]?.[s]?.[a] ?? 0)
    const contexts = Array.from({ length: n }, (_, i) => i)
    // Cumulative products of the target and behaviour probabilities of each trajectory's actions.
    const num = A.map((ai) => {
      let c = 1
      return ai.map((a) => (c *= pe(a)))
    })
    const den = Array.from({ length: HORIZON }, (_, t) => BEHAVIOUR ** (t + 1))
    const ratio = (i: number, t: number) => (t < 0 ? 1 : (num[i]?.[t] ?? 0) / (den[t] ?? 1))
    // Per-decision terms: the history of actions up to step t is one bandit action with propensity den[t].
    const history = (t: number, rewards: readonly number[]): LoggedBandit<number> => ({
      contexts,
      actions: contexts.map(() => 0),
      rewards,
      propensities: contexts.map(() => den[t] ?? 1),
    })
    const pdisTerm: number[] = []
    const wisTerm: number[] = []
    for (let t = 0; t < HORIZON; t++) {
      const data = history(
        t,
        contexts.map((i) => R[i]?.[t] ?? 0),
      )
      const historyTarget = (i: number) => [num[i]?.[t] ?? 0]
      pdisTerm.push(ips(data, historyTarget).value)
      wisTerm.push(snips(data, historyTarget).value)
    }
    const estimates = zeros()
    let pdis = 0
    let wis = 0
    for (let T = 1; T <= HORIZON; T++) {
      pdis += pdisTerm[T - 1] ?? 0
      wis += wisTerm[T - 1] ?? 0
      const returns = contexts.map((i) => (R[i] ?? []).slice(0, T).reduce((x, y) => x + y, 0))
      const is = ips(history(T - 1, returns), (i) => [num[i]?.[T - 1] ?? 0]).value
      let dr = 0
      for (let t = 0; t < T; t++) {
        // One decision of the doubly robust recursion, unrolled: rho_{0:t-1} (V-hat(S_t) + rho_t (R - Q-hat(S_t, A_t))).
        const data: LoggedBandit<number> = {
          contexts,
          actions: contexts.map((i) => A[i]?.[t] ?? 0),
          rewards: contexts.map((i) => ratio(i, t - 1) * (R[i]?.[t] ?? 0)),
          propensities: contexts.map(() => BEHAVIOUR),
        }
        dr += doublyRobust(
          data,
          () => target,
          (i, a) => ratio(i, t - 1) * qAt(T - t, S[i]?.[t] ?? 0, a),
        ).value
      }
      const fqe = target.reduce((acc, q, a) => acc + q * qAt(T, START, a), 0)
      const values: Record<Estimator, number> = { is, pdis, wis, dr, fqe }
      for (const e of ESTIMATORS) estimates[e][T - 1] = values[e]
    }
    for (const e of ESTIMATORS)
      for (let T = 0; T < HORIZON; T++) {
        const err = (estimates[e][T] ?? 0) - (truth[T] ?? 0)
        sq[e][T]! += err * err
        sum[e][T]! += err
      }
    progress((r + 1) / repeats)
  }
  const rmse = zeros()
  const bias = zeros()
  for (const e of ESTIMATORS)
    for (let T = 0; T < HORIZON; T++) {
      rmse[e][T] = Math.sqrt((sq[e][T] ?? 0) / repeats)
      bias[e][T] = (sum[e][T] ?? 0) / repeats
    }
  return { input: inp, T: Array.from({ length: HORIZON }, (_, i) => i + 1), truth, rmse, bias }
}
