/**
 * Shared compute for the online-learning-in-games figure: two learners in self-play on a normal-form game, with every
 * iterate, the running average and the NashConv of both. Hedge (multiplicative weights) and regret matching are the
 * engine's `multiplicativeWeightsAlgorithm` and `regretMatchingAlgorithm` from `omai-engine/games`.
 * `optimisticHedgeAlgorithm` stands in for the optimistic variant the engine lacks (OMAI_ENGINE_GAPS.md,
 * prediction-with-expert-advice-1: an `optimistic` option of `multiplicativeWeightsAlgorithm`); it is built on the
 * engine's `actionValues`.
 */
import {
  actionValues,
  multiplicativeWeightsAlgorithm,
  nashConv,
  type NormalFormGame,
  type NoRegretState,
  regretMatchingAlgorithm,
} from 'omai-engine/games'
import { type Algorithm, iterate } from 'omai-engine/trace'

/** The learning dynamics the figure offers. */
export type Dynamics = 'hedge' | 'optimistic' | 'regret-matching'

/** Options of {@link optimisticHedgeAlgorithm}. */
export interface OptimisticHedgeOptions {
  /** The step size eta of every player. */
  readonly learningRate: number
  /** One starting mixed strategy per player (each with positive entries). */
  readonly initialStrategies: readonly (readonly number[])[]
}

/** The softmax of eta times a vector, computed stably. */
function softmaxScaled(values: readonly number[], eta: number): number[] {
  const z = values.map((v) => v * eta)
  const top = Math.max(...z)
  const w = z.map((v) => Math.exp(v - top))
  const total = w.reduce((a, b) => a + b, 0)
  return w.map((v) => v / total)
}

/**
 * Optimistic Hedge in self-play (Rakhlin and Sridharan 2013; Syrgkanis et al. 2015): every player keeps the cumulative
 * value U of each action against the others' strategies and plays softmax(eta (U + u)), where u is the latest round's
 * values, counted twice as a prediction that the next round repeats it. With u omitted it is the engine's
 * `multiplicativeWeightsAlgorithm`. The state has the engine's `NoRegretState` shape (`regrets` holds U; `joint` is
 * left empty), so the same trace code reads both.
 *
 * @param game - The game.
 * @param options - The step size and the starting strategies.
 * @returns The algorithm; each step is one simultaneous update of every player.
 */
export function optimisticHedgeAlgorithm(
  game: NormalFormGame,
  options: OptimisticHedgeOptions,
): Algorithm<NoRegretState> {
  const eta = options.learningRate
  const start = options.initialStrategies.map((x) => [...x])
  return {
    name: 'optimistic-hedge',
    config: { learningRate: eta },
    init: () => ({
      t: 0,
      strategies: start,
      regrets: start.map((x) => x.map((q) => Math.log(Math.max(q, 1e-300)) / eta)),
      sums: start.map((x) => [...x]),
      weight: 1,
      joint: [],
    }),
    step: (s) => {
      const values = s.strategies.map((_, p) => actionValues(game, p, s.strategies))
      const regrets = s.regrets.map((u, p) => u.map((g, a) => g + (values[p]?.[a] ?? 0)))
      const strategies = regrets.map((u, p) =>
        softmaxScaled(
          u.map((g, a) => g + (values[p]?.[a] ?? 0)),
          eta,
        ),
      )
      const sums = s.sums.map((x, p) => x.map((v, a) => v + (strategies[p]?.[a] ?? 0)))
      return { t: s.t + 1, strategies, regrets, sums, weight: s.weight + 1, joint: [] }
    },
  }
}

/** Every iterate of a self-play run, its running average and how far each is from equilibrium. */
export interface GameTrace {
  /** The strategies of every player at steps 0..T (step 0 is the start). */
  readonly current: number[][][]
  /** The averages of the strategies played so far (the start included), at steps 0..T. */
  readonly average: number[][][]
  /** The NashConv of the current strategies at steps 0..T: the duality gap in a zero-sum game. */
  readonly gapCurrent: number[]
  /** The NashConv of the average strategies at steps 0..T. */
  readonly gapAverage: number[]
}

/**
 * Runs two (or more) players' learning dynamics in self-play and records every step.
 *
 * @param dynamics - Hedge, optimistic Hedge or regret matching.
 * @param game - The game.
 * @param options - The step size (unused by regret matching), the starting strategies and the number of steps.
 * @returns The record of every step.
 */
export function traceDynamics(
  dynamics: Dynamics,
  game: NormalFormGame,
  options: { readonly eta: number; readonly start: readonly (readonly number[])[]; readonly rounds: number },
): GameTrace {
  const { eta, start, rounds } = options
  const algorithm: Algorithm<NoRegretState> =
    dynamics === 'optimistic'
      ? optimisticHedgeAlgorithm(game, { learningRate: eta, initialStrategies: start })
      : dynamics === 'hedge'
        ? multiplicativeWeightsAlgorithm(game, { learningRate: eta, initialStrategies: start })
        : regretMatchingAlgorithm(game, { initialStrategies: start })
  const current: number[][][] = []
  const average: number[][][] = []
  const gapCurrent: number[] = []
  const gapAverage: number[] = []
  for (const { state } of iterate(algorithm, { seed: 0, maxSteps: rounds })) {
    const now = state.strategies.map((x) => [...x])
    const mean = state.sums.map((x) => x.map((v) => v / state.weight))
    current.push(now)
    average.push(mean)
    gapCurrent.push(nashConv(game, now))
    gapAverage.push(nashConv(game, mean))
  }
  return { current, average, gapCurrent, gapAverage }
}

/**
 * Barycentric coordinates on the probability simplex of three actions, drawn as an equilateral triangle with the first
 * action at (0, 0), the second at (1, 0) and the third at (1/2, sqrt(3)/2).
 *
 * @param p - A distribution over three actions.
 * @returns The point in the plane.
 */
export function toTriangle(p: readonly number[]): [number, number] {
  const b = p[1] ?? 0
  const c = p[2] ?? 0
  return [b + c / 2, (c * Math.sqrt(3)) / 2]
}

/**
 * The distribution at a point of the triangle of {@link toTriangle}, kept at least `floor` from every edge so that the
 * learners' logarithms stay finite.
 *
 * @param x - The horizontal coordinate.
 * @param y - The vertical coordinate.
 * @param floor - The smallest probability allowed.
 * @returns A distribution over three actions.
 */
export function fromTriangle(x: number, y: number, floor = 0.02): [number, number, number] {
  const c = (2 * y) / Math.sqrt(3)
  const b = x - c / 2
  const raw = [1 - b - c, b, c].map((v) => Math.max(floor, v))
  const total = raw.reduce((s, v) => s + v, 0)
  return [(raw[0] ?? 0) / total, (raw[1] ?? 0) / total, (raw[2] ?? 0) / total]
}
