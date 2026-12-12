/**
 * Training runs on omai-engine's classic-control environments for the lab's gym trainers. A setup names the environment
 * (CartPole-v1 with a start jitter, or Pendulum-v1 with a torque limit, optional torque levels and a hanging start) and
 * the agent (omai's random, LQR, swing-up, DQN, REINFORCE, A2C, PPO or DDPG agents, or a cross-entropy search over
 * linear threshold policies composed here); `trainGym` runs omai `trainingAlgorithm` on it (in ./gym.worker.ts),
 * recording every episode's states and actions, the agent's `stats` at each episode's end and snapshots of the
 * policy's part of the agent state (`stateToJson`) along the run; `evaluateGym` revives a snapshot on the page and
 * plays one greedy episode with `runEpisode`, from the environment's reset or a given start.
 */
import { a2c, ddpg, dqn, lqrAgent, ppo, randomAgent, reinforce, swingUpAgent } from 'omai-engine/agents'
import type { Json } from 'omai-engine/base'
import {
  cartPole,
  cartPoleModel,
  pendulum,
  pendulumModel,
  type CartPoleState,
  type PendulumState,
} from 'omai-engine/environments'
import { key, keyFromPath, normal, uniform } from 'omai-engine/random'
import {
  behaviourPolicy,
  greedyPolicyOf,
  runEpisode,
  timeLimit,
  trainingAlgorithm,
  transformAction,
  type Agent,
  type Env,
  type TimeLimitState,
} from 'omai-engine/rl'
import { box } from 'omai-engine/space'
import { argsort, mean, std, tensor, toFlat } from 'omai-engine/tensor'
import { iterate, stateFromJson, stateToJson } from 'omai-engine/trace'

// ── Setups ───────────────────────────────────────────────────────────────────────────────────────────────────────────

/** The environment of a run. */
export type EnvSetup =
  | { readonly kind: 'cartPole'; readonly jitter: number }
  | {
      readonly kind: 'pendulum'
      /** The torque limit u (at most 2, Pendulum-v1's own). */
      readonly maxTorque: number
      /** Torque levels in [-u, u] the action is rounded to (0: continuous). */
      readonly levels: number
      /** Every episode starts hanging still (theta = pi) instead of Pendulum-v1's random start. */
      readonly hanging: boolean
    }

/** The DQN settings of a run (omai `dqn` options). */
export interface DqnSetup {
  readonly learningRate: number
  readonly trainFrequency: number
  readonly gradientSteps: number
  readonly batchSize: number
  readonly targetUpdateInterval: number
  readonly bufferSize: number
  readonly double: boolean
  readonly gamma: number
  readonly learningStarts: number
  readonly epsilonEnd: number
  readonly explorationSteps: number
  readonly maxGradNorm: number
  readonly hidden: readonly number[]
}

/** The agent of a run. */
export type AgentSetup =
  | { readonly kind: 'random' }
  | { readonly kind: 'lqr' }
  | { readonly kind: 'swingUp' }
  | { readonly kind: 'cem'; readonly population: number }
  | ({ readonly kind: 'dqn' } & DqnSetup)
  | { readonly kind: 'reinforce'; readonly learningRate: number; readonly hidden: readonly number[] }
  | {
      readonly kind: 'a2c'
      readonly learningRate: number
      readonly hidden: readonly number[]
      readonly nSteps: number
      readonly entCoef: number
    }
  | {
      readonly kind: 'ppo'
      readonly learningRate: number
      readonly hidden: readonly number[]
      readonly nSteps: number
      readonly nEpochs: number
      readonly clipRange: number
    }
  | {
      readonly kind: 'ddpg'
      readonly actorLearningRate: number
      readonly criticLearningRate: number
      readonly noiseSigma: number
      readonly learningStarts: number
    }

export interface GymSetup {
  readonly env: EnvSetup
  readonly agent: AgentSetup
}

/** The length of a run, in episodes or in environment steps, and its seed. */
export interface GymBudget {
  readonly episodes?: number
  readonly steps?: number
  readonly seed: number
}

export interface GymRunInput {
  readonly setup: GymSetup
  readonly budget: GymBudget
}

/** One episode: the environment's states (one more than the actions), the actions as numbers and how it ended. */
export interface EpisodeTrace {
  readonly states: readonly (readonly number[])[]
  readonly actions: readonly number[]
  /** Ended by the environment (a fall), not by the time limit. */
  readonly terminated: boolean
}

/** A played episode with its return. */
export interface PlayedEpisode extends EpisodeTrace {
  readonly return: number
}

/** The policy's part of the agent state after an episode (JSON, `null` for agents that do not learn). */
export interface PolicySnapshot {
  readonly episode: number
  readonly step: number
  readonly state: Json | null
}

export interface GymRunResult {
  readonly returns: readonly number[]
  readonly lengths: readonly number[]
  readonly episodes: readonly EpisodeTrace[]
  /** The agent's `stats` at the end of each episode (NaN before a channel first reports). */
  readonly scalars: Readonly<Record<string, readonly number[]>>
  readonly snapshots: readonly PolicySnapshot[]
  readonly steps: number
  readonly ms: number
}

/** How many policy snapshots a run keeps (evenly spaced over its budget), besides the last. */
const SNAPSHOTS = 24
const CARTPOLE_STEPS = 500
const PENDULUM_STEPS = 200
const HANGING: PendulumState = [Math.PI, 0]

// ── Environments ─────────────────────────────────────────────────────────────────────────────────────────────────────

/** CartPole-v1 whose four state variables start uniform in [-jitter, jitter] (Gymnasium: 0.05). */
function cartPoleEnv(jitter: number): Env<TimeLimitState<CartPoleState>, readonly number[], number> {
  const base = cartPole.create()
  const env: Env<CartPoleState, readonly number[], number> = {
    ...base,
    reset: (k) => {
      const u = jitter > 0 ? toFlat(uniform(k, [4], { low: -jitter, high: jitter })) : [0, 0, 0, 0]
      const s: CartPoleState = [u[0] ?? 0, u[1] ?? 0, u[2] ?? 0, u[3] ?? 0]
      return { state: s, observation: [...s], info: {} }
    },
  }
  return timeLimit(env, CARTPOLE_STEPS)
}

/** Pendulum-v1 with torque limited to [-u, u], optionally rounded to evenly spaced levels and started hanging. */
function pendulumEnv(
  setup: Extract<EnvSetup, { kind: 'pendulum' }>,
): Env<TimeLimitState<PendulumState>, readonly number[], readonly number[]> {
  const base = pendulum.create()
  const started: Env<PendulumState, readonly number[], readonly number[]> = setup.hanging
    ? { ...base, reset: () => ({ state: HANGING, observation: observePendulum(HANGING), info: {} }) }
    : base
  const u = setup.maxTorque
  const levels = torqueLevels(u, setup.levels)
  const limited = transformAction(
    started,
    (a: readonly number[]) => [roundTo(levels, Math.min(u, Math.max(-u, a[0] ?? 0)))],
    box(-u, u, [1], { label: 'torque' }),
  )
  return timeLimit(limited, PENDULUM_STEPS)
}

const observePendulum = (s: PendulumState): number[] => [Math.cos(s[0]), Math.sin(s[0]), s[1]]

/** The torque levels of a pendulum setup (empty: continuous). */
export function torqueLevels(u: number, n: number): number[] {
  return n > 1 ? Array.from({ length: n }, (_, i) => -u + (2 * u * i) / (n - 1)) : []
}

const roundTo = (levels: readonly number[], v: number): number =>
  levels.length === 0
    ? v
    : levels.reduce((best, l) => (Math.abs(l - v) < Math.abs(best - v) ? l : best), levels[0] ?? v)

// ── The cross-entropy method over linear threshold policies ──────────────────────────────────────────────────────────

/** The state of the cross-entropy policy search. */
interface CemSearchState {
  /** The sampling distribution of the policy weights. */
  readonly mean: readonly number[]
  readonly std: readonly number[]
  /** This generation's weight vectors, one episode each. */
  readonly candidates: readonly (readonly number[])[]
  readonly fitness: readonly number[]
  readonly member: number
  readonly episodeReturn: number
  readonly generation: number
}

const pushOf = (w: readonly number[], o: readonly number[]): number =>
  w.reduce((acc, wi, i) => acc + wi * (o[i] ?? 0), 0) > 0 ? 1 : 0

/**
 * The cross-entropy method as a policy search on the cart-pole: a generation draws `population` weight vectors w from
 * N(mean, diag(std^2)), plays one episode with each (push right when w·o > 0), refits mean and std to the best fifth by
 * return, and draws the next generation; the greedy policy uses the mean.
 */
function cemPolicySearch(population: number, eliteFraction = 0.2): Agent<CemSearchState, readonly number[], number> {
  const n = 4
  const draw = (m: readonly number[], s: readonly number[], k: ReturnType<typeof key>) => {
    const z = toFlat(normal(k, [population, n]))
    return Array.from({ length: population }, (_, r) => m.map((mi, j) => mi + (s[j] ?? 1) * (z[r * n + j] ?? 0)))
  }
  const fresh = (m: readonly number[], s: readonly number[], k: ReturnType<typeof key>, generation: number) => ({
    mean: m,
    std: s,
    candidates: draw(m, s, k),
    fitness: [],
    member: 0,
    episodeReturn: 0,
    generation,
  })
  return {
    name: 'cemPolicySearch',
    config: { population, eliteFraction },
    init: (k) => fresh(new Array<number>(n).fill(0), new Array<number>(n).fill(1), k, 0),
    act: (s, o) => pushOf(s.candidates[s.member] ?? s.mean, o),
    greedy: (s, o) => pushOf(s.mean, o),
    learn: (s, tr, k) => {
      const episodeReturn = s.episodeReturn + tr.reward
      if (!(tr.terminated || tr.truncated)) return { ...s, episodeReturn }
      const fitness = [...s.fitness, episodeReturn]
      if (s.member + 1 < s.candidates.length) return { ...s, fitness, member: s.member + 1, episodeReturn: 0 }
      const elites = Math.max(2, Math.round(eliteFraction * population))
      const order = toFlat(argsort(tensor(fitness.map((f) => -f))))
      const rows = order.slice(0, elites).map((i) => s.candidates[i] ?? s.mean)
      return fresh(toFlat(mean(tensor(rows), 0)), toFlat(std(tensor(rows), 0)), k, s.generation + 1)
    },
    stats: (s) => ({ generation: s.generation, sigma: s.std.reduce((a, b) => a + b, 0) / n }),
  }
}

// ── Runs ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

/** A setup's environment and agent, closed over their types: training and greedy evaluation. */
interface GymKit {
  train(budget: GymBudget, progress: (fraction: number) => void): GymRunResult
  evaluate(snapshot: Json | null, start: readonly number[] | undefined, seed: number): PlayedEpisode
}

interface KitParts<G, S, A> {
  /** The policy's part of the agent state, kept in snapshots (null: the agent does not learn). */
  readonly keep: (g: G) => Partial<G> | null
  readonly stateOf: (s: S) => number[]
  readonly startOf: (v: readonly number[]) => S
  readonly actionOf: (a: A) => number
  /** Evaluate with the behaviour policy instead of the greedy one (the random agent). */
  readonly explore?: boolean
}

function kitOf<G, S, A>(
  env: Env<TimeLimitState<S>, readonly number[], A>,
  agent: Agent<G, readonly number[], A>,
  parts: KitParts<G, S, A>,
): GymKit {
  const snapshotOf = (g: G): Json | null => {
    const kept = parts.keep(g)
    return kept === null ? null : stateToJson(kept)
  }
  return {
    train(budget, progress) {
      const started = performance.now()
      const episodes: EpisodeTrace[] = []
      let current: { states: number[][]; actions: number[]; terminated: boolean } | null = null
      // The training environment records every step it takes, so each episode can be replayed as it happened.
      const recorded: Env<TimeLimitState<S>, readonly number[], A> = {
        ...env,
        step: (s, a, k) => {
          const r = env.step(s, a, k)
          const c = current ?? { states: [parts.stateOf(s.inner)], actions: [], terminated: false }
          c.actions.push(parts.actionOf(a))
          c.states.push(parts.stateOf(r.state.inner))
          c.terminated = r.terminated
          current = r.terminated || r.truncated ? null : c
          if (current === null) episodes.push(c)
          return r
        },
      }
      const alg = trainingAlgorithm(recorded, agent, {
        checkpoints: false,
        ...(budget.episodes === undefined ? {} : { episodes: budget.episodes }),
      })
      const scalars: Record<string, number[]> = {}
      const snapshots: PolicySnapshot[] = []
      const byEpisodes = budget.episodes !== undefined
      const total = byEpisodes ? (budget.episodes ?? 1) : (budget.steps ?? 1)
      let nextSnapshot = 0
      let finished = 0
      let steps = 0
      let returns: readonly number[] = []
      let lengths: readonly number[] = []
      let last: G | undefined
      for (const { state } of iterate(alg, { seed: budget.seed, maxSteps: budget.steps ?? 100_000_000 })) {
        steps = state.totalSteps
        last = state.agent
        if (state.episode > finished) {
          finished = state.episode
          const stats = agent.stats?.(state.agent) ?? {}
          for (const [name, v] of Object.entries(stats)) {
            const series = (scalars[name] ??= new Array<number>(finished - 1).fill(Number.NaN))
            series.push(v)
          }
          const at = byEpisodes ? finished : steps
          if (at >= nextSnapshot) {
            snapshots.push({ episode: finished - 1, step: steps, state: snapshotOf(state.agent) })
            nextSnapshot = at + total / SNAPSHOTS
          }
          returns = state.returns
          lengths = state.lengths
        }
        if (steps % 200 === 0) progress(Math.min(1, (byEpisodes ? finished : steps) / total))
      }
      const lastSnapshot = snapshots.at(-1)
      if (last !== undefined && finished > 0 && lastSnapshot?.episode !== finished - 1)
        snapshots.push({ episode: finished - 1, step: steps, state: snapshotOf(last) })
      for (const series of Object.values(scalars)) while (series.length < finished) series.push(Number.NaN)
      return {
        returns: [...returns],
        lengths: [...lengths],
        episodes: episodes.slice(0, finished),
        scalars,
        snapshots,
        steps,
        ms: performance.now() - started,
      }
    },
    evaluate(snapshot, start, seed) {
      const fresh = agent.init(key(seed))
      const g: G = snapshot === null ? fresh : { ...fresh, ...(stateFromJson(snapshot) as Partial<G>) }
      const policy = parts.explore === true ? behaviourPolicy(agent, g) : greedyPolicyOf(agent, g)
      const ep = runEpisode(
        env,
        policy,
        keyFromPath(seed, 'lab/gym/evaluate'),
        start === undefined ? {} : { start: { inner: parts.startOf(start), t: 0 } },
      )
      return {
        states: ep.states.map((s) => parts.stateOf(s.inner)),
        actions: ep.actions.map(parts.actionOf),
        return: ep.return,
        terminated: ep.terminated,
      }
    },
  }
}

const angleOf = (o: readonly number[]): readonly number[] => [Math.atan2(o[1] ?? 0, o[0] ?? 1), o[2] ?? 0]

/** The environment and agent of a setup. */
export function gymKit(setup: GymSetup): GymKit {
  const { env: e, agent: a } = setup
  if (e.kind === 'cartPole') {
    const env = cartPoleEnv(e.jitter)
    const parts = {
      stateOf: (s: CartPoleState) => [...s],
      startOf: (v: readonly number[]): CartPoleState => [v[0] ?? 0, v[1] ?? 0, v[2] ?? 0, v[3] ?? 0],
      actionOf: (u: number) => u,
    }
    switch (a.kind) {
      case 'random':
        return kitOf(env, randomAgent(env), { ...parts, keep: () => null, explore: true })
      case 'lqr':
        return kitOf(env, lqrAgent<number>(cartPoleModel()), { ...parts, keep: () => null })
      case 'cem':
        return kitOf(env, cemPolicySearch(a.population), { ...parts, keep: (g) => ({ mean: g.mean }) })
      case 'dqn': {
        const { kind: _kind, ...options } = a
        return kitOf(env, dqn(env, options), { ...parts, keep: (g) => ({ params: g.params }) })
      }
      case 'reinforce':
        return kitOf(env, reinforce(env, { learningRate: a.learningRate, hidden: a.hidden }), {
          ...parts,
          keep: (g) => ({ params: g.params }),
        })
      case 'a2c':
        return kitOf(
          env,
          a2c(env, { learningRate: a.learningRate, hidden: a.hidden, nSteps: a.nSteps, entCoef: a.entCoef }),
          { ...parts, keep: (g) => ({ params: g.params }) },
        )
      case 'ppo':
        return kitOf(
          env,
          ppo(env, {
            learningRate: a.learningRate,
            hidden: a.hidden,
            nSteps: a.nSteps,
            nEpochs: a.nEpochs,
            clipRange: a.clipRange,
          }),
          { ...parts, keep: (g) => ({ params: g.params }) },
        )
      default:
        throw new Error(`the cart-pole has no ${a.kind} agent`)
    }
  }
  const env = pendulumEnv(e)
  const levels = torqueLevels(e.maxTorque, e.levels)
  const parts = {
    stateOf: (s: PendulumState) => [...s],
    startOf: (v: readonly number[]): PendulumState => [v[0] ?? 0, v[1] ?? 0],
    // The torque applied: the agent's, clipped to the limit and rounded to a level.
    actionOf: (u: readonly number[]) => roundTo(levels, Math.min(e.maxTorque, Math.max(-e.maxTorque, u[0] ?? 0))),
  }
  switch (a.kind) {
    case 'random':
      return kitOf(env, randomAgent(env), { ...parts, keep: () => null, explore: true })
    case 'lqr':
      return kitOf(env, lqrAgent<readonly number[]>(pendulumModel(), { toState: angleOf }), {
        ...parts,
        keep: () => null,
      })
    case 'swingUp':
      return kitOf(env, swingUpAgent({ maxTorque: e.maxTorque, switchAngle: 0.6 }), { ...parts, keep: () => null })
    case 'ddpg':
      return kitOf(
        env,
        ddpg(env, {
          actorLearningRate: a.actorLearningRate,
          criticLearningRate: a.criticLearningRate,
          noiseSigma: a.noiseSigma,
          learningStarts: a.learningStarts,
        }),
        { ...parts, keep: (g) => ({ actor: g.actor }) },
      )
    default:
      throw new Error(`the pendulum has no ${a.kind} agent`)
  }
}

/** Train a setup (the worker's job). */
export function trainGym(input: GymRunInput, progress: (fraction: number) => void): GymRunResult {
  return gymKit(input.setup).train(input.budget, progress)
}

/** One episode of a snapshot's greedy policy (behaviour policy for the random agent), from a start or a reset. */
export function evaluateGym(
  setup: GymSetup,
  snapshot: Json | null,
  start: readonly number[] | undefined,
  seed: number,
): PlayedEpisode {
  return gymKit(setup).evaluate(snapshot, start, seed)
}
