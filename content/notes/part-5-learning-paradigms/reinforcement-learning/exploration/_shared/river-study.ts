/**
 * Exploration on RiverSwim (omai `makeRiverSwim`): a chain of n states where swimming left always succeeds and pays
 * 0.005 at the left bank, and swimming right against the current advances with probability 0.35 (0.4 at the left
 * bank) and pays 1 at the right bank. Episodes last H steps from the left bank. The study trains several learners for
 * the same number of episodes and reports their cumulative regret against the optimal H-step value; the trace records
 * one PSRL run episode by episode (the posterior and the sampled MDP).
 */
import {
  countBonusModule,
  type EpisodicExplorationState,
  intrinsicReward,
  psrlAgent,
  qLearning,
  rmaxAgent,
  type TabularState,
  ucbviAgent,
} from 'omai-engine/agents'
import { makeRiverSwim } from 'omai-engine/environments'
import { keyFromPath, split } from 'omai-engine/random'
import {
  addTransition,
  type Agent,
  finiteHorizonValueIteration,
  mdpFromEnv,
  samplePosteriorMdp,
  timeLimit,
  trainAgent,
  transitionCounts,
} from 'omai-engine/rl'

export type Learner = 'epsilon-greedy' | 'optimistic-q' | 'count-bonus' | 'r-max' | 'ucb-vi' | 'psrl'

export const LEARNER_LABELS: Record<Learner, string> = {
  'epsilon-greedy': '$\\varepsilon$-greedy Q-learning',
  'optimistic-q': 'optimistic initial values',
  'count-bonus': 'Q-learning + count bonus',
  'r-max': 'R-max',
  'ucb-vi': 'UCB-VI',
  psrl: 'PSRL',
}

/** The largest reward of one step (the right bank's). */
export const R_MAX = 1

export type ChainInput = {
  readonly n: number
  readonly horizon: number
  readonly episodes: number
  readonly repeats: number
  readonly seed: number
  readonly learners: readonly Learner[]
  /** R-max's visit threshold m. */
  readonly m: number
  /** UCB-VI's bonus scale c. */
  readonly scale: number
  /** The count bonus β of β / √N(s, a). */
  readonly beta: number
  /** ε of the ε-greedy learner. */
  readonly epsilon: number
  /** PSRL's Dirichlet prior weight α0 on every next state. */
  readonly prior: number
}

export type LearnerResult = {
  /** Mean cumulative regret after each episode. */
  readonly regret: number[]
  /** Mean visits per state over the whole run. */
  readonly visits: number[]
  /** Share of runs whose last episode reached the right bank. */
  readonly solved: number
}

export type ChainStudy = {
  /** The optimal expected H-step return from the left bank. */
  readonly optimal: number
  readonly results: Partial<Record<Learner, LearnerResult>>
}

/** The episodic RiverSwim environment and its exact model. */
export function river(n: number, horizon: number) {
  const base = makeRiverSwim({ n })
  return { env: timeLimit(base, horizon), mdp: mdpFromEnv(base, 1) }
}

/** The optimal expected H-step return from the left bank (backward induction on the true model). */
export function optimalValue(n: number, horizon: number): number {
  return finiteHorizonValueIteration(river(n, horizon).mdp, horizon).values[0][0]
}

/** PSRL's reward noise σ: rewards have a N(0, σ²) prior on their mean and Gaussian noise of variance σ². */
export const SIGMA = 0.5

/** PSRL's posterior options for a Dirichlet prior weight α0 (omai `samplePosteriorMdp`, `psrlAgent`). */
const posterior = (prior: number) => ({
  transitionPrior: prior,
  rewardPrior: { mean: 0, sd: SIGMA },
  noiseSd: SIGMA,
})

/** Q-learning's step size and discount in this study. */
const ALPHA = 0.1
const GAMMA = 0.95

type AnyAgent = Agent<unknown, number, number>

function makeLearner(learner: Learner, input: ChainInput, env: ReturnType<typeof river>['env']): AnyAgent {
  const { horizon } = input
  switch (learner) {
    case 'epsilon-greedy':
      return qLearning(env, { alpha: ALPHA, gamma: GAMMA, epsilon: input.epsilon }) as AnyAgent
    case 'optimistic-q':
      return qLearning(env, { alpha: ALPHA, gamma: GAMMA, epsilon: 0, initialValue: R_MAX / (1 - GAMMA) }) as AnyAgent
    case 'count-bonus':
      // Values start at β / (1 − γ), the value of a path of unvisited pairs (see the count-based exploration note).
      return intrinsicReward(
        qLearning(env, { alpha: ALPHA, gamma: GAMMA, epsilon: input.epsilon, initialValue: input.beta / (1 - GAMMA) }),
        countBonusModule(env, { beta: input.beta, on: 'state-action' }),
      ) as unknown as AnyAgent
    case 'r-max':
      return rmaxAgent(env, { horizon, visitThreshold: input.m, rMax: R_MAX }) as unknown as AnyAgent
    case 'ucb-vi':
      return ucbviAgent(env, { horizon, bonusScale: input.scale, rMax: R_MAX }) as unknown as AnyAgent
    case 'psrl':
      return psrlAgent(env, { horizon, ...posterior(input.prior) }) as unknown as AnyAgent
  }
}

/** Visits per state from whatever table the learner keeps. */
function visitsOf(learner: Learner, state: unknown, n: number): number[] {
  const perPair: ArrayLike<number> =
    learner === 'r-max' || learner === 'ucb-vi' || learner === 'psrl'
      ? (state as EpisodicExplorationState).counts.n
      : learner === 'count-bonus'
        ? (state as { agent: TabularState }).agent.visits
        : (state as TabularState).visits
  return Array.from({ length: n }, (_, s) => perPair[2 * s] + perPair[2 * s + 1])
}

/** Every chosen learner, `repeats` runs each, on the same chain. */
export function chainStudy(input: ChainInput, progress: (fraction: number) => void = () => {}): ChainStudy {
  const { env } = river(input.n, input.horizon)
  const optimal = optimalValue(input.n, input.horizon)
  const results: Partial<Record<Learner, LearnerResult>> = {}
  const total = input.learners.length * input.repeats
  let done = 0
  input.learners.forEach((learner, li) => {
    const regret = new Array(input.episodes).fill(0)
    const visits = new Array(input.n).fill(0)
    let solved = 0
    for (let r = 0; r < input.repeats; r++) {
      const agent = makeLearner(learner, input, env)
      const run = trainAgent(env, agent, {
        episodes: input.episodes,
        key: keyFromPath(input.seed, li, r),
        checkpoints: false,
      })
      let cumulative = 0
      run.returns.forEach((g, e) => {
        cumulative += optimal - g
        regret[e] += cumulative / input.repeats
      })
      visitsOf(learner, run.agent, input.n).forEach((v, s) => (visits[s] += v / input.repeats))
      if ((run.returns[run.returns.length - 1] ?? 0) > 0.5) solved += 1 / input.repeats
      done += 1
      progress(done / total)
    }
    results[learner] = { regret, visits, solved }
  })
  return { optimal, results }
}

export type PsrlEpisode = {
  /** The sampled probability that swimming right advances one state, per state (the last state: that it stays). */
  readonly sampled: number[]
  /** Its posterior mean and standard deviation at the start of the episode. */
  readonly mean: number[]
  readonly sd: number[]
  /** Times swimming right was tried in each state before the episode. */
  readonly tries: number[]
  /** The sampled MDP's first action in each state (0 left, 1 right). */
  readonly policy: number[]
  /** The sampled mean reward of swimming right at the right bank. */
  readonly bankReward: number
  /** The states visited in the episode, in order. */
  readonly path: number[]
  /** The episode's return. */
  readonly ret: number
}

export type PsrlTraceInput = {
  readonly n: number
  readonly horizon: number
  readonly episodes: number
  readonly seed: number
  readonly prior: number
}

/** One PSRL run on RiverSwim, recorded episode by episode. */
export function psrlTrace(input: PsrlTraceInput): PsrlEpisode[] {
  const { n, horizon } = input
  const base = makeRiverSwim({ n })
  const { prior } = input
  let counts = transitionCounts(n, 2)
  const out: PsrlEpisode[] = []
  for (let e = 0; e < input.episodes; e++) {
    const [kSample, kReset, kSteps] = split(keyFromPath(input.seed, e), 3)
    const model = samplePosteriorMdp(counts, kSample, posterior(prior))
    const plan = finiteHorizonValueIteration(model, horizon)
    const target = (s: number) => (s === n - 1 ? s : s + 1)
    const sampled: number[] = []
    const mean: number[] = []
    const sd: number[] = []
    const tries: number[] = []
    for (let s = 0; s < n; s++) {
      const i = s * 2 + 1
      sampled.push(model.transitions[i * n + target(s)])
      const a0 = n * prior + counts.n[i]
      const aj = prior + (counts.next[i]?.[target(s)] ?? 0)
      const m = aj / a0
      mean.push(m)
      sd.push(Math.sqrt((m * (1 - m)) / (a0 + 1)))
      tries.push(counts.n[i])
    }
    const stepKeys = split(kSteps, horizon)
    let state = base.reset(kReset).state
    const path = [state]
    let ret = 0
    for (let h = 0; h < horizon; h++) {
      const a = plan.policy[h][state]
      const step = base.step(state, a, stepKeys[h])
      counts = addTransition(counts, state, a, step.reward, step.state)
      ret += step.reward
      state = step.state
      path.push(state)
    }
    out.push({
      sampled,
      mean,
      sd,
      tries,
      policy: plan.policy[0].slice(0, n),
      bankReward: model.rewards[(n - 1) * 2 + 1],
      path,
      ret,
    })
  }
  return out
}
