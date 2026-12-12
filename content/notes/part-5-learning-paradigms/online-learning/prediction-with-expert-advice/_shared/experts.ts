/**
 * Shared compute for the prediction-with-expert-advice figures: seeded loss and prediction streams, and the per-round
 * record of an omai-engine experts rule as plain arrays. The rules come from `omai-engine/optim` (`hedgeRule`,
 * `followTheLeader`, `weightedMajority`, `fixedShare`, `variableShare`) and run under the engine's
 * `expertsAlgorithm`; Exp3 is the engine's `exp4Algorithm` with identity advice.
 */
import { exp4Algorithm, expertsAlgorithm, type ExpertsRule } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** An experts problem as plain arrays: `[T, N]` losses, and for weighted majority the predictions and outcomes. */
export interface PlainProblem {
  readonly losses: number[][]
  readonly predictions?: number[][]
  readonly outcomes?: number[]
}

/** The per-round record of one run, as plain arrays (index t - 1 holds round t). */
export interface ExpertsTrace {
  /** The distribution over experts played in each round. */
  readonly probabilities: number[][]
  /** The learner's cumulative loss after each round. */
  readonly learnerLoss: number[]
  /** The smallest cumulative loss of a single expert after each round. */
  readonly bestLoss: number[]
  /** Cumulative loss minus the best single expert's so far, after each round. */
  readonly regret: number[]
  /** Every expert's cumulative loss after the last round. */
  readonly expertLosses: number[]
}

/**
 * Runs an engine experts rule over a problem, one round per step, and keeps every round's distribution and losses.
 *
 * @param rule - An omai-engine experts rule.
 * @param problem - The `[T, N]` losses (and, for weighted majority, the predictions and outcomes).
 * @param seed - The run's seed (only randomised rules use it).
 * @returns The record of every round.
 */
export function traceExperts<S>(rule: ExpertsRule<S>, problem: PlainProblem, seed = 0): ExpertsTrace {
  const rounds = problem.losses.length
  const probabilities: number[][] = []
  const learnerLoss: number[] = []
  const bestLoss: number[] = []
  const regret: number[] = []
  let expertLosses: number[] = []
  for (const { t, state } of iterate(expertsAlgorithm(rule, problem), { seed, maxSteps: rounds })) {
    if (t === 0) continue
    const best = Math.min(...state.expertLosses)
    probabilities.push([...state.probabilities])
    learnerLoss.push(state.cumulativeLoss)
    bestLoss.push(best)
    regret.push(state.cumulativeLoss - best)
    expertLosses = [...state.expertLosses]
  }
  return { probabilities, learnerLoss, bestLoss, regret, expertLosses }
}

/**
 * Exp3 on the same losses under bandit feedback: the engine's Exp4 with expert i always recommending arm i. The regret is
 * the pseudo-regret, the learner's expected cumulative loss minus the best arm's, after each round.
 *
 * @param losses - The `[T, N]` losses in [0, 1].
 * @param eta - The learning rate (default the engine's tuned sqrt(2 ln N / (N T))).
 * @param seed - The seed of the arm draws.
 * @returns The regret after each round and the arm distribution of each round.
 */
export function traceExp3(
  losses: number[][],
  eta: number | undefined,
  seed: number,
): { regret: number[]; probabilities: number[][] } {
  const n = losses[0]?.length ?? 0
  const identity = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)))
  const alg = exp4Algorithm(identity, losses, eta === undefined ? {} : { eta })
  const cumulative = new Array<number>(n).fill(0)
  const regret: number[] = []
  const probabilities: number[][] = []
  for (const { t, state } of iterate(alg, { seed, maxSteps: losses.length })) {
    if (t === 0) continue
    const row = losses[t - 1] ?? []
    for (let i = 0; i < n; i++) cumulative[i] = (cumulative[i] ?? 0) + (row[i] ?? 0)
    regret.push(state.expectedLoss - Math.min(...cumulative))
    probabilities.push([...state.armProbabilities])
  }
  return { regret, probabilities }
}

/**
 * Bernoulli losses: expert i loses 1 with probability `means[i]` in each round, independently.
 *
 * @param seed - The seed.
 * @param rounds - T.
 * @param means - One loss probability per expert.
 * @returns The `[T, N]` losses in {0, 1}.
 */
export function bernoulliLosses(seed: number, rounds: number, means: readonly number[]): number[][] {
  const n = means.length
  const u = toFlat(new Generator(keyFromPath(seed, 1)).uniform([rounds, n]))
  return Array.from({ length: rounds }, (_, t) =>
    Array.from({ length: n }, (_, i) => ((u[t * n + i] ?? 1) < (means[i] ?? 0) ? 1 : 0)),
  )
}

/**
 * The sequence that defeats follow the leader with two experts: (1/2, 0), then (0, 1) and (1, 0) alternating, so the
 * leader changes every round and is always the expert about to lose.
 *
 * @param rounds - T.
 * @returns The `[T, 2]` losses.
 */
export function alternatingLosses(rounds: number): number[][] {
  return Array.from({ length: rounds }, (_, t) => (t === 0 ? [0.5, 0] : t % 2 === 1 ? [0, 1] : [1, 0]))
}

/** A binary prediction problem for weighted majority: the experts' predictions, the outcomes and the 0/1 losses. */
export interface BinaryProblem {
  readonly predictions: number[][]
  readonly outcomes: number[]
  readonly losses: number[][]
}

/**
 * Fair-coin outcomes, and N experts each wrong independently with its own error rate: the first expert's is `best`, the
 * others rise evenly to `worst`.
 *
 * @param seed - The seed.
 * @param rounds - T.
 * @param experts - N (at least 2).
 * @param best - The best expert's error rate.
 * @param worst - The worst expert's error rate.
 * @returns Predictions, outcomes and losses.
 */
export function binaryExperts(
  seed: number,
  rounds: number,
  experts: number,
  best: number,
  worst: number,
): BinaryProblem {
  const g = new Generator(keyFromPath(seed, 2))
  const coin = toFlat(g.uniform([rounds]))
  const flips = toFlat(g.uniform([rounds, experts]))
  const rate = (i: number) => best + ((worst - best) * i) / Math.max(1, experts - 1)
  const outcomes = Array.from({ length: rounds }, (_, t) => ((coin[t] ?? 0) < 0.5 ? 1 : 0))
  const losses = Array.from({ length: rounds }, (_, t) =>
    Array.from({ length: experts }, (_, i) => ((flips[t * experts + i] ?? 1) < rate(i) ? 1 : 0)),
  )
  const predictions = losses.map((row, t) =>
    row.map((wrong) => (wrong === 1 ? 1 - (outcomes[t] ?? 0) : (outcomes[t] ?? 0))),
  )
  return { predictions, outcomes, losses }
}

/**
 * The adversary against deterministic weighted majority with two experts that always disagree (expert 1 predicts 0,
 * expert 2 predicts 1): each outcome is the opposite of the weighted vote. The vote follows the expert with fewer
 * mistakes (expert 2 on ties), so the learner errs every round while the experts' mistakes split evenly.
 *
 * @param rounds - T.
 * @returns Predictions, outcomes and losses.
 */
export function adversarialMajority(rounds: number): BinaryProblem {
  const mistakes = [0, 0]
  const outcomes: number[] = []
  for (let t = 0; t < rounds; t++) {
    const vote = (mistakes[1] ?? 0) <= (mistakes[0] ?? 0) ? 1 : 0
    const y = 1 - vote
    outcomes.push(y)
    mistakes[y === 1 ? 0 : 1] = (mistakes[y === 1 ? 0 : 1] ?? 0) + 1
  }
  const predictions = outcomes.map(() => [0, 1])
  const losses = outcomes.map((y) => [y === 0 ? 0 : 1, y === 1 ? 0 : 1])
  return { predictions, outcomes, losses }
}

/** The tracking figure's planted best expert in each quarter of the 1000 rounds: it switches three times. */
export const SWITCH_SCHEDULE = [0, 1, 2, 0]

/**
 * The tracking figure's losses: four experts and 1000 rounds; in each quarter the planted expert of
 * {@link SWITCH_SCHEDULE} loses with probability 0.2 and the others with 0.6. Fixed seed, so the figure's numbers do not
 * move.
 *
 * @returns The `[1000, 4]` losses and the planted expert of each round.
 */
export function switchingLosses(): { losses: number[][]; planted: number[] } {
  const rounds = 1000
  const n = 4
  const segment = rounds / SWITCH_SCHEDULE.length
  const r = new Generator(7)
  const planted: number[] = []
  const losses = Array.from({ length: rounds }, (_, t) => {
    const best = SWITCH_SCHEDULE[Math.floor(t / segment)] ?? 0
    planted.push(best)
    return Array.from({ length: n }, (_, i) => (item(r.uniform([])) < (i === best ? 0.2 : 0.6) ? 1 : 0))
  })
  return { losses, planted }
}

/**
 * Converts the share rate alpha of the note's fixed share, p = alpha / N + (1 - alpha) v, to the engine's
 * `fixedShare`, which mixes w = (1 - a) v + a (1 - v) / (N - 1): the two agree when a = alpha (N - 1) / N.
 *
 * @param alpha - The note's share rate.
 * @param n - The number of experts.
 * @returns The engine's alpha.
 */
export function engineShareRate(alpha: number, n: number): number {
  return (alpha * (n - 1)) / n
}
