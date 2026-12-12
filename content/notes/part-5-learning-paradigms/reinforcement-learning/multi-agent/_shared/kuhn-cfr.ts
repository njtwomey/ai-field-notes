/**
 * Counterfactual regret minimisation on Kuhn poker, for the CFR note: the exploitability of the average strategy at
 * logarithmically spaced iterations for each engine variant (`cfrAlgorithm` with CFR, CFR+, linear and discounted
 * CFR, and `mccfrAlgorithm` with external sampling), and the average strategy at each checkpoint.
 */
import {
  cfrAlgorithm,
  exploitability,
  gameTree,
  kuhnPoker,
  mccfrAlgorithm,
  type GameTree,
  type TabularPolicy,
} from 'omai-engine/games'
import { iterate } from 'omai-engine/trace'

/** The variants of the figure. */
export type CfrVariant = 'cfr' | 'cfr+' | 'linear' | 'discounted' | 'mccfr'

/** The Kuhn poker tree (58 nodes, 12 information sets), built once. */
export const KUHN: GameTree = gameTree(kuhnPoker())

/** The average strategy from the summed, reach-weighted strategies of every information set (uniform where empty). */
export function averageFromSums(tree: GameTree, sums: readonly ArrayLike<number>[]): TabularPolicy {
  const policy: Record<string, number[]> = {}
  tree.infosets.forEach((info, i) => {
    const s = Array.from(sums[i] ?? [], Number)
    const total = s.reduce((a, b) => a + b, 0)
    policy[info.key] = total > 0 ? s.map((v) => v / total) : info.actions.map(() => 1 / info.actions.length)
  })
  return policy
}

/** Iterations 1 .. n at about `count` logarithmically spaced points (integers, without repeats, n included). */
export function logCheckpoints(n: number, count = 60): number[] {
  const out = new Set<number>()
  for (let k = 0; k < count; k++) out.add(Math.max(1, Math.round(Math.exp((Math.log(n) * k) / (count - 1)))))
  out.add(n)
  return [...out].sort((a, b) => a - b)
}

/** One variant's curve: the checkpoints, the exploitability of the average strategy there, and the strategies. */
export interface CfrCurve {
  readonly t: number[]
  readonly exploitability: number[]
  readonly policies: TabularPolicy[]
}

/**
 * Run one variant for `iterations` iterations and record the average strategy at the checkpoints.
 *
 * @param variant - The variant.
 * @param iterations - Iterations (each one walks the tree once per player; MCCFR samples instead).
 * @param seed - The seed of Monte Carlo CFR's samples.
 * @returns The curve.
 */
export function cfrCurve(variant: CfrVariant, iterations: number, seed = 1): CfrCurve {
  const marks = new Set(logCheckpoints(iterations))
  const algorithm =
    variant === 'mccfr' ? mccfrAlgorithm(KUHN, { sampling: 'external' }) : cfrAlgorithm(KUHN, { variant })
  const t: number[] = []
  const gap: number[] = []
  const policies: TabularPolicy[] = []
  for (const { t: step, state } of iterate<{ readonly policySums: readonly Float64Array[] }>(algorithm, {
    maxSteps: iterations,
    seed,
  })) {
    if (!marks.has(step)) continue
    const policy = averageFromSums(KUHN, state.policySums)
    t.push(step)
    gap.push(exploitability(KUHN, policy))
    policies.push(policy)
  }
  return { t, exploitability: gap, policies }
}

/** Probability of the second action (bet, or call when facing a bet) at an information set. */
export const betProbability = (policy: TabularPolicy, key: string): number => policy[key]?.[1] ?? 0.5
