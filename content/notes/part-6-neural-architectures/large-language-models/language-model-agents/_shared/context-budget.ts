/**
 * The context-budget simulator of the agent-memory note. An agent works through n steps; step t adds a turn of
 * `action + observations[t]` tokens, and each observation carries one fact the task may need later. Four strategies
 * decide what the model reads before each call: everything (no management), the latest turns that fit (truncation),
 * a fixed-size summary of evicted turns plus the latest turns (summarisation), or retrieved notes plus the latest turn
 * (external memory). The simulator counts the context read at each call and the chance that each step's fact is still
 * available at the final call. Observation sizes of the long task come from the engine's seeded generator.
 */
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** The four memory strategies. */
export type Strategy = 'none' | 'truncate' | 'summarise' | 'memory'
export const STRATEGIES: readonly Strategy[] = ['none', 'truncate', 'summarise', 'memory']
export const STRATEGY_LABELS: Readonly<Record<Strategy, string>> = {
  none: 'no management',
  truncate: 'truncation',
  summarise: 'summarisation',
  memory: 'external memory',
}

/** A task: the fixed prompt, the tokens of each action, and the tokens of each step's observation. */
export interface BudgetTask {
  readonly prompt: number
  readonly action: number
  readonly observations: readonly number[]
}

/** The settings of the strategies. */
export interface BudgetOptions {
  /** The context window in tokens. */
  readonly budget: number
  /** Tokens of the running summary. */
  readonly summary: number
  /** Probability that a fact survives one summarisation, in [0, 1]. */
  readonly retention: number
  /** Probability that retrieval returns the note of a needed fact, in [0, 1]. */
  readonly recall: number
  /** Notes retrieved into each call. */
  readonly retrieved: number
  /** Tokens of one note. */
  readonly note: number
}

/** What one strategy did over the task. */
export interface StrategyRun {
  /** Context read by the call after each step (index t - 1 for step t). */
  readonly context: number[]
  /** Probability that the fact of each step is available at the final call. */
  readonly available: number[]
  /** Tokens read by every call, summarisation calls included. */
  readonly read: number
  /** First step after which the context exceeds the budget (no management only), or undefined. */
  readonly overflow?: number
  /** Steps whose turns were summarised, in the order of the summarisation events. */
  readonly summarised?: readonly (readonly number[])[]
}

/** The worked example: a 600-token prompt, 100-token actions and six observations. */
export const WORKED_TASK: BudgetTask = { prompt: 600, action: 100, observations: [800, 300, 1200, 500, 900, 400] }

/**
 * A long task with n observations of median 500 tokens, log-normally spread and clipped to [100, 4000].
 *
 * @param n - The number of steps.
 * @param seed - A non-negative integer seed.
 */
export function longTask(n: number, seed: number): BudgetTask {
  const z = toFlat(new Generator(keyFromPath(seed, 5)).normal([n])) as number[]
  const observations = z.map((v) => Math.min(4000, Math.max(100, Math.round(500 * Math.exp(0.7 * v)))))
  return { prompt: 1000, action: 150, observations }
}

/** Run one strategy over a task. */
export function runStrategy(task: BudgetTask, strategy: Strategy, o: BudgetOptions): StrategyRun {
  const turns = task.observations.map((x) => task.action + x)
  const n = turns.length
  const P = task.prompt
  const context: number[] = []
  let read = 0
  if (strategy === 'none') {
    let total = P
    let overflow: number | undefined
    for (let t = 0; t < n; t++) {
      total += turns[t] ?? 0
      context.push(total)
      read += total
      if (overflow === undefined && total > o.budget) overflow = t + 1
    }
    return { context, available: turns.map(() => (overflow === undefined ? 1 : 0)), read, overflow }
  }
  if (strategy === 'truncate') {
    let first = 0
    for (let t = 0; t < n; t++) {
      let kept = turns.slice(first, t + 1).reduce((a, b) => a + b, 0)
      while (first < t && P + kept > o.budget) kept -= turns[first++] ?? 0
      context.push(P + kept)
      read += P + kept
    }
    return { context, available: turns.map((_, s) => (s >= first ? 1 : 0)), read }
  }
  if (strategy === 'summarise') {
    let first = 0
    let hasSummary = false
    const passes = new Array<number>(n).fill(0)
    const summarised: number[][] = []
    for (let t = 0; t < n; t++) {
      let kept = turns.slice(first, t + 1).reduce((a, b) => a + b, 0)
      const head = () => P + (hasSummary ? o.summary : 0)
      if (head() + kept > o.budget) {
        const evicted: number[] = []
        while (first < t && P + o.summary + kept > o.budget / 2) {
          evicted.push(first)
          kept -= turns[first++] ?? 0
        }
        if (evicted.length > 0) {
          read += head() + evicted.reduce((a, s) => a + (turns[s] ?? 0), 0)
          for (let s = 0; s < first; s++) passes[s] = (passes[s] ?? 0) + 1
          hasSummary = true
          summarised.push(evicted.map((s) => s + 1))
        }
      }
      context.push(head() + kept)
      read += head() + kept
    }
    return { context, available: passes.map((k) => o.retention ** k), read, summarised }
  }
  for (let t = 0; t < n; t++) {
    const c = P + Math.min(o.retrieved, t) * o.note + (turns[t] ?? 0)
    context.push(c)
    read += c
  }
  return { context, available: turns.map((_, s) => (s === n - 1 ? 1 : o.recall)), read }
}
