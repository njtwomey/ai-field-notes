/**
 * The random walk of Sutton and Barto as a test bed for prediction: a chain of states, a uniformly random step left or
 * right, a reward at each end (omai `makeRandomWalk`, with its exact values `randomWalkValues`), seeded episodes
 * (`runEpisode`) shared by every method, and the learners that estimate the values from them: TD(0) (`td0`), n-step TD
 * (`nStepTd`; n = ∞ is constant-α every-visit Monte Carlo) and TD(λ) with accumulating, replacing or dutch traces
 * (`tdLambda`; dutch traces are true online TD(λ)). Errors are the root-mean-squared error over the states.
 */
import { nStepTd, td0, tdLambda } from 'omai-engine/agents'
import { makeRandomWalk, randomWalkValues } from 'omai-engine/environments'
import { keyFromPath } from 'omai-engine/random'
import { type Agent, epsilonGreedy, runEpisode, type Transition } from 'omai-engine/rl'

export type Walk = {
  /** The number of non-terminal states. */
  readonly n: number
  readonly leftReward: number
  readonly rightReward: number
}

/** The 19-state walk of Sutton and Barto's chapters 7 and 12: −1 on the left, +1 on the right. */
export const WALK19: Walk = { n: 19, leftReward: -1, rightReward: 1 }

/** The 5-state walk of Example 6.2: 0 on the left, 1 on the right. */
export const WALK5: Walk = { n: 5, leftReward: 0, rightReward: 1 }

/** One episode as its transitions. */
export type WalkEpisode = readonly Transition<number, number>[]

/** The prediction methods, each with its parameter. */
export type Method =
  | { readonly kind: 'n-step'; readonly n: number }
  | { readonly kind: 'monte-carlo' }
  | { readonly kind: 'td-lambda'; readonly lambda: number; readonly trace: TraceKind }

/** Eligibility traces: accumulating, replacing, or dutch (true online TD(λ)). */
export type TraceKind = 'accumulating' | 'replacing' | 'dutch'

/** The exact values of the uniformly random policy, undiscounted. */
export function trueValues(walk: Walk): number[] {
  return randomWalkValues(walk)
}

/**
 * Seeded episodes of the random policy: `episodes[r][e]` is episode e of run r, from the key
 * `keyFromPath(seed, r, e)`, so a longer or wider study keeps the earlier episodes.
 */
export function walkEpisodes(walk: Walk, runs: number, episodes: number, seed: number): WalkEpisode[][] {
  const env = makeRandomWalk(walk)
  const step = (_o: number, k: Parameters<typeof epsilonGreedy>[2]) => epsilonGreedy([0, 0], 1, k)
  return Array.from({ length: runs }, (_, r) =>
    Array.from({ length: episodes }, (_, e) => {
      const ep = runEpisode(env, step, keyFromPath(seed, r, e))
      return ep.actions.map((action, t) => ({
        observation: ep.observations[t],
        action,
        reward: ep.rewards[t],
        nextObservation: ep.observations[t + 1],
        terminated: t === ep.length - 1 && ep.terminated,
        truncated: t === ep.length - 1 && ep.truncated,
      }))
    }),
  )
}

/** An engine agent with the reader of its value estimates. */
type Predictor = {
  readonly agent: Agent<unknown, number, number>
  readonly values: (state: unknown) => ArrayLike<number>
}

const fromAgent = <G>(agent: Agent<G, number, number>, values: (state: G) => ArrayLike<number>): Predictor => ({
  agent: agent as unknown as Agent<unknown, number, number>,
  values: (s) => values(s as G),
})

/** The learner of a method with step size `alpha`, discount `gamma` (default 1) and every value starting at `init`. */
export function predictor(walk: Walk, method: Method, alpha: number, init = 0, gamma = 1): Predictor {
  const env = makeRandomWalk(walk)
  switch (method.kind) {
    case 'n-step':
      return method.n === 1
        ? fromAgent(td0(env, { alpha, gamma, initialValue: init }), (s) => s.V)
        : fromAgent(nStepTd(env, { n: method.n, alpha, gamma, initialValue: init }), (s) => s.V)
    case 'monte-carlo':
      return fromAgent(nStepTd(env, { n: Infinity, alpha, gamma, initialValue: init }), (s) => s.V)
    case 'td-lambda':
      return fromAgent(
        tdLambda(env, { alpha, gamma, lambda: method.lambda, trace: method.trace, initialValue: init }),
        (s) => s.V,
      )
  }
}

/** Errors above this are reported as this (a diverging learner overflows). */
export const ERROR_CAP = 10

/** The root-mean-squared error of estimates against the truth, capped at {@link ERROR_CAP}. */
export function rmsError(values: ArrayLike<number>, truth: readonly number[]): number {
  let total = 0
  for (let i = 0; i < truth.length; i++) total += (values[i] - truth[i]) ** 2
  const e = Math.sqrt(total / truth.length)
  return Number.isFinite(e) ? Math.min(e, ERROR_CAP) : ERROR_CAP
}

/** The estimates after each episode of one run: `[before any, after episode 1, ...]`. */
export function estimatesByEpisode(walk: Walk, method: Method, alpha: number, run: readonly WalkEpisode[], init = 0) {
  const p = predictor(walk, method, alpha, init)
  let s = p.agent.init(keyFromPath(0, 0))
  const out: number[][] = [Array.from(p.values(s))]
  for (const ep of run) {
    for (const t of ep) s = p.agent.learn(s, t, keyFromPath(0, 1))
    out.push(Array.from(p.values(s)))
  }
  return out
}

/** The RMS error after each episode (index 0 before any), averaged over the runs. */
export function errorCurve(
  walk: Walk,
  method: Method,
  alpha: number,
  runs: readonly (readonly WalkEpisode[])[],
  init = 0,
) {
  const truth = trueValues(walk)
  const curve = new Array<number>((runs[0]?.length ?? 0) + 1).fill(0)
  for (const run of runs) {
    estimatesByEpisode(walk, method, alpha, run, init).forEach((v, e) => (curve[e] += rmsError(v, truth) / runs.length))
  }
  return curve
}

/** The RMS error averaged over the states, the episodes after the first update and the runs: one number per step size. */
export function sweep(
  walk: Walk,
  method: Method,
  alphas: readonly number[],
  runs: readonly (readonly WalkEpisode[])[],
  init = 0,
) {
  return alphas.map((alpha) => {
    const curve = errorCurve(walk, method, alpha, runs, init)
    return curve.slice(1).reduce((a, b) => a + b, 0) / Math.max(curve.length - 1, 1)
  })
}

/** One step of a TD(λ) walk-through: the state left, the TD error, the traces after the step and the values after it. */
export type TraceStep = {
  readonly state: number
  readonly next: number
  readonly reward: number
  readonly delta: number
  readonly traces: number[]
  readonly values: number[]
}

/**
 * A TD(λ) walk-through: the learner (`tdLambda`) runs the earlier episodes of a run, then each step of the chosen
 * episode is kept with its TD error, traces and values. Step 0 is the state before the episode.
 */
export function traceEpisode(
  walk: Walk,
  options: { readonly lambda: number; readonly gamma: number; readonly alpha: number; readonly trace: TraceKind },
  run: readonly WalkEpisode[],
  episode: number,
): { readonly start: number[]; readonly steps: TraceStep[] } {
  const env = makeRandomWalk(walk)
  const agent = tdLambda(env, {
    alpha: options.alpha,
    gamma: options.gamma,
    lambda: options.lambda,
    trace: options.trace,
  })
  let s = agent.init(keyFromPath(0, 0))
  for (let e = 0; e < episode; e++) for (const t of run[e] ?? []) s = agent.learn(s, t, keyFromPath(0, 1))
  const start = Array.from(s.V)
  const steps: TraceStep[] = []
  for (const t of run[episode] ?? []) {
    s = agent.learn(s, t, keyFromPath(0, 1))
    // The engine clears `z` when the episode ends; `lastTraces` keeps the traces that weighted this step's TD error.
    const used = Array.from(s.lastTraces ?? new Float64Array(walk.n))
    steps.push({
      state: t.observation,
      next: t.nextObservation,
      reward: t.reward,
      delta: s.tdError,
      traces: used,
      values: Array.from(s.V),
    })
  }
  return { start, steps }
}
