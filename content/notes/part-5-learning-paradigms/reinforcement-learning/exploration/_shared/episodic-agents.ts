/**
 * Episodic tabular exploration agents for the exploration chapter. Each one keeps visit counts, builds a model of the
 * MDP from them at the start of every episode, plans in it for the episode's H steps by backward induction (omai
 * `qFromV` with γ = 1 on a `tabularMdp`) and follows that plan until the episode ends:
 *
 * - R-max: pairs tried fewer than m times lead to an absorbing state that pays the largest reward on every step.
 * - UCB-VI: the empirical model with a bonus c H / √N(s, a) added to each reward, values clipped at their largest
 *   possible size.
 * - PSRL: one MDP drawn from the posterior (Dirichlet transitions, Gaussian rewards), solved exactly.
 *
 * They follow omai's `Agent` contract, so `trainAgent` runs them beside omai's own learners. Stand-ins for the
 * missing engine agents `rmaxAgent`, `ucbviAgent` and `psrlAgent` (OMAI_ENGINE_GAPS.md, section exploration-1).
 */
import { dirichlet, type Key, normal, split } from 'omai-engine/random'
import { type Agent, qFromV, type TabularMdp, tabularMdp, type Transition } from 'omai-engine/rl'

/** Visit statistics of a tabular MDP: pair counts, next-state counts and reward sums, indexed (s, a) and (s, a, s'). */
export type Counts = {
  readonly nStates: number
  readonly nActions: number
  /** N(s, a) at `s * nActions + a`. */
  readonly n: Float64Array
  /** N(s, a, s') at `(s * nActions + a) * nStates + s'`. */
  readonly next: Float64Array
  /** The sum of the rewards received after (s, a). */
  readonly rewardSum: Float64Array
}

export function emptyCounts(nStates: number, nActions: number): Counts {
  return {
    nStates,
    nActions,
    n: new Float64Array(nStates * nActions),
    next: new Float64Array(nStates * nActions * nStates),
    rewardSum: new Float64Array(nStates * nActions),
  }
}

/** The counts after one more transition (a new object; the old one is unchanged). */
export function addTransition(c: Counts, s: number, a: number, r: number, s2: number): Counts {
  const i = s * c.nActions + a
  const n = Float64Array.from(c.n)
  const next = Float64Array.from(c.next)
  const rewardSum = Float64Array.from(c.rewardSum)
  n[i] += 1
  next[i * c.nStates + s2] += 1
  rewardSum[i] += r
  return { ...c, n, next, rewardSum }
}

/** A finite-horizon plan: `policy[h][s]` and the values `values[h][s]` of the model it was planned in (values[H] = 0). */
export type Plan = { readonly policy: number[][]; readonly values: number[][] }

/**
 * Backward induction over `horizon` steps: V_H = 0 and, for h = H − 1 down to 0, Q_h = r + P V_{h+1} (omai `qFromV`
 * with γ = 1), π_h(s) = argmax_a Q_h(s, a), V_h(s) = min(max_a Q_h(s, a), cap (H − h)). The cap is the largest reward
 * per step; it only matters for optimistic models whose values would otherwise exceed what any policy can collect.
 */
export function planFiniteHorizon(mdp: TabularMdp, horizon: number, cap = Infinity): Plan {
  let V: number[] = new Array(mdp.nStates).fill(0)
  const policy: number[][] = new Array(horizon)
  const values: number[][] = new Array(horizon + 1)
  values[horizon] = V
  for (let h = horizon - 1; h >= 0; h--) {
    const Q = qFromV(mdp, V, 1)
    const pi = Q.map((row) => row.reduce((best, q, a) => (q > row[best] ? a : best), 0))
    V = Q.map((row, s) => Math.min(row[pi[s]], cap * (horizon - h)))
    policy[h] = pi
    values[h] = V
  }
  return { policy, values }
}

/** The expected H-step return from each state of following `plan` in the true MDP (a policy evaluation by backups). */
export function evaluatePlan(mdp: TabularMdp, plan: Plan): number[] {
  const horizon = plan.policy.length
  let V: number[] = new Array(mdp.nStates).fill(0)
  for (let h = horizon - 1; h >= 0; h--) {
    const Q = qFromV(mdp, V, 1)
    V = Q.map((row, s) => row[plan.policy[h][s]])
  }
  return V
}

/** A row-stochastic table [s][a][s'] and rewards [s][a] as omai's `tabularMdp`, undiscounted (episodic). */
function modelOf(transitions: number[][][], rewards: number[][]): TabularMdp {
  return tabularMdp({ transitions, rewards, gamma: 1 })
}

/** The empirical next-state distribution of a visited pair. */
function empirical(c: Counts, s: number, a: number): number[] {
  const i = s * c.nActions + a
  return Array.from({ length: c.nStates }, (_, s2) => c.next[i * c.nStates + s2] / c.n[i])
}

/** The R-max model: known pairs (N ≥ m) as estimated; unknown pairs move to an extra state that pays rMax for ever. */
export function rmaxModel(c: Counts, m: number, rMax: number): TabularMdp {
  const S = c.nStates
  const heaven = Array.from({ length: S + 1 }, (_, s2) => (s2 === S ? 1 : 0))
  const transitions: number[][][] = []
  const rewards: number[][] = []
  for (let s = 0; s <= S; s++) {
    transitions.push([])
    rewards.push([])
    for (let a = 0; a < c.nActions; a++) {
      const i = s * c.nActions + a
      if (s < S && c.n[i] >= m) {
        transitions[s].push([...empirical(c, s, a), 0])
        rewards[s].push(c.rewardSum[i] / c.n[i])
      } else {
        transitions[s].push(heaven)
        rewards[s].push(rMax)
      }
    }
  }
  return modelOf(transitions, rewards)
}

/**
 * The UCB-VI model: the empirical model with the bonus b(s, a) = c H rMax / √N(s, a) added to the mean reward.
 * An unvisited pair keeps the state and pays H rMax, so the value cap makes it as good as anything can be.
 */
export function ucbviModel(c: Counts, horizon: number, scale: number, rMax: number): TabularMdp {
  const S = c.nStates
  const transitions: number[][][] = []
  const rewards: number[][] = []
  for (let s = 0; s < S; s++) {
    transitions.push([])
    rewards.push([])
    for (let a = 0; a < c.nActions; a++) {
      const i = s * c.nActions + a
      if (c.n[i] > 0) {
        transitions[s].push(empirical(c, s, a))
        rewards[s].push(c.rewardSum[i] / c.n[i] + (scale * horizon * rMax) / Math.sqrt(c.n[i]))
      } else {
        transitions[s].push(Array.from({ length: S }, (_, s2) => (s2 === s ? 1 : 0)))
        rewards[s].push(horizon * rMax)
      }
    }
  }
  return modelOf(transitions, rewards)
}

/**
 * One MDP drawn from the PSRL posterior: P(· | s, a) ~ Dirichlet(α0 + N(s, a, ·)) (omai `dirichlet`) and
 * r(s, a) ~ N(ΣR / (N + 1), σ² / (N + 1)), the posterior of a mean reward under a N(0, σ²) prior and Gaussian noise of
 * variance σ² (omai `normal`).
 */
export function psrlSample(c: Counts, k: Key, prior: number, sigma: number): TabularMdp {
  const S = c.nStates
  const keys = split(k, S * c.nActions + 1)
  const noise = normal(keys[S * c.nActions], [S * c.nActions]).data
  const transitions: number[][][] = []
  const rewards: number[][] = []
  for (let s = 0; s < S; s++) {
    transitions.push([])
    rewards.push([])
    for (let a = 0; a < c.nActions; a++) {
      const i = s * c.nActions + a
      const alpha = Array.from({ length: S }, (_, s2) => prior + c.next[i * S + s2])
      const p = Array.from(dirichlet(keys[i], alpha, 1).data)
      const total = p.reduce((acc, v) => acc + v, 0)
      transitions[s].push(p.map((v) => v / total))
      rewards[s].push(c.rewardSum[i] / (c.n[i] + 1) + (sigma / Math.sqrt(c.n[i] + 1)) * noise[i])
    }
  }
  return modelOf(transitions, rewards)
}

/** The state of an episodic model-based agent. */
export type EpisodicState = {
  readonly counts: Counts
  /** The plan of the current episode. */
  readonly plan: Plan
  /** Steps taken in the current episode. */
  readonly h: number
  readonly episodes: number
  /** The model planned in at the start of each episode so far (kept only with `keepModels`). */
  readonly models: readonly TabularMdp[]
}

type EpisodicSpec = {
  readonly name: string
  readonly nStates: number
  readonly nActions: number
  readonly horizon: number
  readonly cap: number
  readonly keepModels?: boolean
  readonly model: (counts: Counts, k: Key) => TabularMdp
}

function episodicAgent(spec: EpisodicSpec): Agent<EpisodicState, number, number> {
  const { horizon } = spec
  const start = (counts: Counts, k: Key, episodes: number, models: readonly TabularMdp[]): EpisodicState => {
    const model = spec.model(counts, k)
    // Planning is over the true states only; R-max's extra state is never the agent's own.
    return {
      counts,
      plan: planFiniteHorizon(model, horizon, spec.cap),
      h: 0,
      episodes,
      models: spec.keepModels ? [...models, model] : models,
    }
  }
  const action = (state: EpisodicState, observation: number) =>
    state.plan.policy[Math.min(state.h, horizon - 1)][observation]
  return {
    name: spec.name,
    config: { horizon },
    init: (k) => start(emptyCounts(spec.nStates, spec.nActions), k, 0, []),
    act: action,
    greedy: action,
    learn: (state, t: Transition<number, number>, k) => {
      const counts = addTransition(state.counts, t.observation, t.action, t.reward, t.nextObservation)
      if (t.terminated || t.truncated || state.h + 1 >= horizon)
        return start(counts, k, state.episodes + 1, state.models)
      return { ...state, counts, h: state.h + 1 }
    },
  }
}

/** R-max with visit threshold `m` (Brafman and Tennenholtz 2002), episodic. */
export function rmaxAgent(o: { nStates: number; nActions: number; horizon: number; m: number; rMax: number }) {
  return episodicAgent({
    name: 'r-max',
    nStates: o.nStates,
    nActions: o.nActions,
    horizon: o.horizon,
    cap: Infinity,
    model: (c) => rmaxModel(c, o.m, o.rMax),
  })
}

/** UCB-VI with a Hoeffding-style bonus c H rMax / √N(s, a) (after Azar, Osband and Munos 2017). */
export function ucbviAgent(o: { nStates: number; nActions: number; horizon: number; scale: number; rMax: number }) {
  return episodicAgent({
    name: 'ucb-vi',
    nStates: o.nStates,
    nActions: o.nActions,
    horizon: o.horizon,
    cap: o.rMax,
    model: (c) => ucbviModel(c, o.horizon, o.scale, o.rMax),
  })
}

/** Posterior sampling for RL (Strens 2000; Osband, Russo and Van Roy 2013). */
export function psrlAgent(o: {
  nStates: number
  nActions: number
  horizon: number
  prior?: number
  sigma?: number
  keepModels?: boolean
}) {
  return episodicAgent({
    name: 'psrl',
    nStates: o.nStates,
    nActions: o.nActions,
    horizon: o.horizon,
    cap: Infinity,
    keepModels: o.keepModels ?? false,
    model: (c, k) => psrlSample(c, k, o.prior ?? 1, o.sigma ?? 1),
  })
}
