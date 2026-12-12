/**
 * Independent Q-learners in a repeated two-player matrix game, for the Markov-games note: each player runs engine
 * tabular Q-learning (`qLearning`, discount 0) inside engine `independentLearners`, sees no state (the stage game has
 * one) and learns only from its own payoff. The trace records the joint actions and each player's action values.
 */
import { independentLearners, qLearning } from 'omai-engine/agents'
import { matrixGame, type Bimatrix } from 'omai-engine/environments'
import {
  bimatrixGame,
  matchingPennies,
  payoffMatrices,
  prisonersDilemma,
  stagHunt,
  supportEnumeration,
} from 'omai-engine/games'
import { keyFromPath } from 'omai-engine/random'
import { jointEnv, type ParallelEnv } from 'omai-engine/rl'
import { discrete } from 'omai-engine/space'

/** The preset games. */
export type GameId = 'prisoners' | 'pennies' | 'stag' | 'penalty'

/** A 2 x 2 game: A[i][j] is the row player's payoff and B[i][j] the column player's for actions i and j. */
export interface Preset {
  readonly label: string
  readonly actions: readonly [string, string]
  readonly a: number[][]
  readonly b: number[][]
}

const engineGame = (game: Parameters<typeof payoffMatrices>[0]) => {
  const [a, b] = payoffMatrices(game)
  return { a, b }
}

/** The preset games: three classics from `omai-engine/games` and a coordination game with a miscoordination penalty. */
export const PRESETS: Record<GameId, Preset> = {
  prisoners: { label: "prisoner's dilemma", actions: ['cooperate', 'defect'], ...engineGame(prisonersDilemma()) },
  pennies: { label: 'matching pennies', actions: ['heads', 'tails'], ...engineGame(matchingPennies()) },
  stag: { label: 'stag hunt', actions: ['stag', 'hare'], ...engineGame(stagHunt()) },
  penalty: {
    label: 'coordination with a penalty',
    actions: ['risky', 'safe'],
    a: [
      [10, -20],
      [-20, 5],
    ],
    b: [
      [10, -20],
      [-20, 5],
    ],
  },
}

/** A repeated matrix game whose players observe nothing (the stage game has one state), as a parallel environment. */
export function statelessMatrixGame(a: readonly (readonly number[])[], b: readonly (readonly number[])[]) {
  const payoffs: Bimatrix = a.map((row, i) => row.map((v, j): [number, number] => [v, b[i]?.[j] ?? 0]))
  const inner = matrixGame.create({ payoffs })
  const zero = { player_0: 0, player_1: 0 }
  const one = discrete(1)
  const env: typeof inner = {
    ...inner,
    observationSpaces: { player_0: one, player_1: one },
    reset: (k) => ({ ...inner.reset(k), observations: zero }),
    step: (s, actions, k) => ({ ...inner.step(s, actions, k), observations: zero }),
  }
  return env as ParallelEnv<unknown, number, number>
}

/** Input of {@link independentQTrace}. */
export interface IndependentQInput {
  readonly a: readonly (readonly number[])[]
  readonly b: readonly (readonly number[])[]
  readonly alpha: number
  readonly epsilon: number
  readonly rounds: number
  /** Rounds in the trailing window of the joint-action shares. */
  readonly window: number
  readonly seed: number
}

/** What {@link independentQTrace} returns, at up to about 400 sampled rounds. */
export interface IndependentQTrace {
  /** The sampled rounds (1-based). */
  readonly t: number[]
  /** Share of each joint action (index 2 i + j) among the last `window` rounds, at each sampled round. */
  readonly share: number[][]
  /** Each player's action values at each sampled round: q[player][action][sample]. */
  readonly q: number[][][]
  /** Share of each joint action over the last quarter of the run. */
  readonly final: number[]
}

/**
 * Two independent epsilon-greedy Q-learners (engine `independentLearners` of `qLearning` with discount 0) playing a
 * repeated 2 x 2 game.
 *
 * @param input - Payoffs, step size, exploration rate, rounds, window and seed.
 * @returns The sampled joint-action shares and action values.
 */
export function independentQTrace(input: IndependentQInput): IndependentQTrace {
  const { a, b, alpha, epsilon, rounds, window, seed } = input
  const game = statelessMatrixGame(a, b)
  const spaces = { observationSpace: discrete(1), actionSpace: discrete(2) }
  const learners = independentLearners(game, { learner: () => qLearning(spaces, { alpha, gamma: 0, epsilon }) })
  const env = jointEnv(game)
  let G = learners.init(keyFromPath(seed, 0))
  let { state, observation } = env.reset(keyFromPath(seed, 1))
  const every = Math.max(1, Math.floor(rounds / 400))
  const tailStart = rounds - Math.max(1, Math.floor(rounds / 4))
  const t: number[] = []
  const share: number[][] = [[], [], [], []]
  const q: number[][][] = [
    [[], []],
    [[], []],
  ]
  const recent: number[] = []
  const counts = [0, 0, 0, 0]
  const tail = [0, 0, 0, 0]
  for (let r = 0; r < rounds; r++) {
    const action = learners.act(G, observation, keyFromPath(seed, 2, r))
    const step = env.step(state, action, keyFromPath(seed, 3, r))
    const transition = {
      observation,
      action,
      reward: step.reward,
      nextObservation: step.observation,
      terminated: false,
      truncated: false,
      info: step.info,
    }
    G = learners.learn(G, transition, keyFromPath(seed, 4, r))
    state = step.state
    observation = step.observation
    const joint = 2 * (action['player_0'] ?? 0) + (action['player_1'] ?? 0)
    recent.push(joint)
    counts[joint] = (counts[joint] ?? 0) + 1
    if (recent.length > window) {
      const out = recent.shift() ?? 0
      counts[out] = (counts[out] ?? 0) - 1
    }
    if (r >= tailStart) tail[joint] = (tail[joint] ?? 0) + 1
    if ((r + 1) % every === 0 || r === rounds - 1) {
      t.push(r + 1)
      for (let j = 0; j < 4; j++) share[j]?.push((counts[j] ?? 0) / recent.length)
      const tables = G as Readonly<Record<string, { readonly Q: Float64Array }>>
      ;['player_0', 'player_1'].forEach((p, i) => {
        q[i]?.[0]?.push(tables[p]?.Q[0] ?? 0)
        q[i]?.[1]?.push(tables[p]?.Q[1] ?? 0)
      })
    }
  }
  const n = tail.reduce((s, v) => s + v, 0)
  return { t, share, q, final: tail.map((v) => v / Math.max(1, n)) }
}

/** Every Nash equilibrium of a 2 x 2 game (engine support enumeration), as each player's probability of action 0. */
export function equilibria(a: readonly (readonly number[])[], b: readonly (readonly number[])[]) {
  const game = bimatrixGame(
    a.map((r) => [...r]),
    b.map((r) => [...r]),
  )
  return supportEnumeration(game).map((e) => ({
    p: e.strategies[0]?.[0] ?? 0,
    q: e.strategies[1]?.[0] ?? 0,
    payoffs: e.payoffs,
  }))
}
