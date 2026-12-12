/**
 * Self-play on symmetric two-player zero-sum games with three actions, for the self-play note: one learner trained
 * against copies of itself by four rules, each built from engine game-theory calls. The trace holds the strategy of
 * the learner and of its time average at every iteration, and how far each is from equilibrium.
 */
import {
  bestResponses,
  bimatrixGame,
  fictitiousPlayAlgorithm,
  multiplicativeWeightsAlgorithm,
  nashConv,
  rockPaperScissors,
  solveZeroSum,
  type NormalFormGame,
} from 'omai-engine/games'
import { iterate } from 'omai-engine/trace'

/** The games of the figure. */
export type SelfPlayGame = 'rps' | 'weighted'

/** The self-play rules of the figure. */
export type SelfPlayRule = 'latest' | 'fictitious' | 'hedge' | 'psro'

/** Rock-paper-scissors in which rock beating scissors pays 2: the equilibrium is (1/4, 1/2, 1/4). */
export function weightedRockPaperScissors(): NormalFormGame {
  return bimatrixGame(
    [
      [0, -1, 2],
      [1, 0, -1],
      [-2, 1, 0],
    ],
    undefined,
    {
      name: 'weighted rock-paper-scissors',
      actionNames: [
        ['rock', 'paper', 'scissors'],
        ['rock', 'paper', 'scissors'],
      ],
    },
  )
}

/** The game for an id. */
export function selfPlayGame(id: SelfPlayGame): NormalFormGame {
  return id === 'rps' ? rockPaperScissors() : weightedRockPaperScissors()
}

/** The row player's payoff matrix of a two-player game. */
function rowMatrix(game: NormalFormGame): number[][] {
  const [m, n] = [game.shape[0] ?? 0, game.shape[1] ?? 0]
  return Array.from({ length: m }, (_, i) => Array.from({ length: n }, (_, j) => game.payoffs[0]?.[i * n + j] ?? 0))
}

/** Exploitability of a strategy played by both seats of a symmetric zero-sum game: NashConv / 2. */
export function exploitabilityOf(game: NormalFormGame, x: readonly number[]): number {
  return nashConv(game, [x, x]) / 2
}

/** One trace: the learner's strategy and its running average at every iteration, with their exploitability. */
export interface SelfPlayTrace {
  readonly current: number[][]
  readonly average: number[][]
  readonly currentGap: number[]
  readonly averageGap: number[]
  /** PSRO only: the population (pure strategies) after each iteration. */
  readonly population?: number[][]
}

const unit = (k: number, n: number) => Array.from({ length: n }, (_, i) => (i === k ? 1 : 0))

/**
 * Naive self-play: each iteration the learner is replaced by a best response to its latest self (engine
 * `bestResponses`, ties to the first action).
 */
export function latestResponseTrace(game: NormalFormGame, iterations: number, start = 0): SelfPlayTrace {
  const n = game.shape[0] ?? 3
  const current: number[][] = [unit(start, n)]
  for (let t = 1; t <= iterations; t++) {
    const x = current[t - 1] ?? unit(start, n)
    current.push(unit(bestResponses(game, 0, [x, x])[0] ?? 0, n))
  }
  return withAverages(game, current)
}

/**
 * Fictitious self-play: each iteration the learner plays a best response to the average of its past strategies
 * (engine `fictitiousPlayAlgorithm`; both seats start from the same pure strategy, so they stay equal).
 */
export function fictitiousTrace(game: NormalFormGame, iterations: number, start = 0): SelfPlayTrace {
  const n = game.shape[0] ?? 3
  const counts = [unit(start, n), unit(start, n)]
  const algorithm = fictitiousPlayAlgorithm(game, { initialCounts: counts })
  const current: number[][] = [unit(start, n)]
  const average: number[][] = [unit(start, n)]
  for (const { t, state } of iterate(algorithm, { maxSteps: iterations, seed: 0 })) {
    if (t === 0) continue
    const c = state.counts[0] ?? []
    const total = c.reduce((s, v) => s + v, 0)
    average.push(c.map((v) => v / total))
    current.push(unit(state.plays.at(-1)?.[0] ?? 0, n))
  }
  return gaps(game, current, average)
}

/**
 * No-regret self-play: both seats run Hedge (engine `multiplicativeWeightsAlgorithm`) from a strategy near one corner;
 * the current strategies circle the equilibrium while their average approaches it.
 */
export function hedgeTrace(game: NormalFormGame, iterations: number, rate: number, start = 0): SelfPlayTrace {
  const n = game.shape[0] ?? 3
  const x0 = Array.from({ length: n }, (_, i) => (i === start ? 0.8 : 0.2 / (n - 1)))
  const algorithm = multiplicativeWeightsAlgorithm(game, { learningRate: rate, initialStrategies: [x0, x0] })
  const current: number[][] = [x0]
  for (const { t, state } of iterate(algorithm, { maxSteps: iterations, seed: 0 })) {
    if (t === 0) continue
    current.push([...(state.strategies[0] ?? x0)])
  }
  return withAverages(game, current)
}

/**
 * Policy-space response oracles (Lanctot et al. 2017) on a symmetric zero-sum matrix game, with pure strategies as
 * policies: solve the game restricted to the population for its equilibrium (the meta-strategy, engine
 * `solveZeroSum`), add a best response to the meta-strategy (engine `bestResponses`), and repeat. Stands in for a
 * missing engine `psro` (OMAI_ENGINE_GAPS.md); the current strategy is the meta-strategy's mixture.
 */
export function psroTrace(game: NormalFormGame, iterations: number, start = 0): SelfPlayTrace {
  const n = game.shape[0] ?? 3
  const full = rowMatrix(game)
  const population = [start]
  const current: number[][] = []
  const populations: number[][] = []
  for (let t = 0; t <= iterations; t++) {
    const restricted = population.map((i) => population.map((j) => full[i]?.[j] ?? 0))
    const meta = solveZeroSum(restricted).row
    const x = Array.from({ length: n }, () => 0)
    population.forEach((k, i) => (x[k] = (x[k] ?? 0) + (meta[i] ?? 0)))
    current.push(x)
    populations.push([...population])
    const br = bestResponses(game, 0, [x, x])[0] ?? 0
    if (!population.includes(br)) population.push(br)
  }
  const gap = current.map((x) => exploitabilityOf(game, x))
  return { current, average: current, currentGap: gap, averageGap: gap, population: populations }
}

function withAverages(game: NormalFormGame, current: number[][]): SelfPlayTrace {
  const n = current[0]?.length ?? 0
  const sum = Array.from({ length: n }, () => 0)
  const average = current.map((x, t) => {
    x.forEach((v, i) => (sum[i] = (sum[i] ?? 0) + v))
    return sum.map((v) => v / (t + 1))
  })
  return gaps(game, current, average)
}

function gaps(game: NormalFormGame, current: number[][], average: number[][]): SelfPlayTrace {
  return {
    current,
    average,
    currentGap: current.map((x) => exploitabilityOf(game, x)),
    averageGap: average.map((x) => exploitabilityOf(game, x)),
  }
}

/** The equilibrium of the symmetric zero-sum game (engine `solveZeroSum`). */
export function equilibriumOf(game: NormalFormGame): number[] {
  return [...solveZeroSum(rowMatrix(game)).row]
}

/** A probability vector over (rock, paper, scissors) as a point of the triangle with corners (0, 0), (1, 0), (1/2, √3/2). */
export function toTriangle(p: readonly number[]): [number, number] {
  const [, b = 0, c = 0] = p
  return [b + c / 2, (c * Math.sqrt(3)) / 2]
}
