/**
 * The smokers-and-friends Markov logic network of Richardson and Domingos (2006), on omai-engine's Markov logic:
 * `smokes(X) -> cancer(X)` and `friends(X, Y) -> (smokes(X) <-> smokes(Y))`, grounded over a few people. Used by
 * the Markov logic notes: exact marginals with the friendship relation observed, and the network the weight-learning
 * study samples worlds from.
 */
import {
  groundMln,
  mlnExact,
  withWeights,
  type GroundMln,
  type MarkovLogicNetwork,
  type World,
} from 'omai-engine/logic'

/** The people, in order; a domain of n people takes the first n. */
export const PEOPLE = ['anna', 'bob', 'chris', 'dan', 'emma'] as const

/** The two formulas of the example, in the order of their weights. */
export const SMOKERS_FORMULAS = ['smokes(X) -> cancer(X)', 'friends(X,Y) -> (smokes(X) <-> smokes(Y))'] as const

/** The smokers network over the first `n` people with the given weights of its two formulas. */
export function smokersNetwork(n: number, weights: readonly [number, number]): MarkovLogicNetwork {
  return {
    domain: PEOPLE.slice(0, n),
    formulas: SMOKERS_FORMULAS.map((formula, i) => ({ weight: weights[i] ?? 0, formula })),
  }
}

export type Friendship = 'chain' | 'star' | 'everyone' | 'nobody'

/** Friendship patterns over n people, as unordered pairs of indices. */
export function friendPairs(pattern: Friendship, n: number): [number, number][] {
  const out: [number, number][] = []
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      const keep = pattern === 'everyone' || (pattern === 'chain' && j === i + 1) || (pattern === 'star' && i === 0)
      if (keep) out.push([i, j])
    }
  return out
}

/** The friendship relation as evidence: friends(x, y) true for each pair in both directions, false otherwise. */
export function friendsEvidence(n: number, pairs: readonly (readonly [number, number])[]): World {
  const ev: Record<string, boolean> = {}
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) ev[`friends(${PEOPLE[i]},${PEOPLE[j]})`] = false
  for (const [i, j] of pairs) {
    ev[`friends(${PEOPLE[i]},${PEOPLE[j]})`] = true
    ev[`friends(${PEOPLE[j]},${PEOPLE[i]})`] = true
  }
  return ev
}

const GROUND = new Map<number, GroundMln>()
/** The ground network over n people, grounded once per domain size (weights are swapped in, not re-grounded). */
function groundFor(n: number): GroundMln {
  let g = GROUND.get(n)
  if (!g) {
    g = groundMln(smokersNetwork(n, [0, 0]))
    GROUND.set(n, g)
  }
  return g
}

/** What the exact computation reports. */
export interface SmokersMarginals {
  readonly people: readonly string[]
  /** P(smokes(x)) and P(cancer(x)) for each person, given the evidence. */
  readonly smokes: number[]
  readonly cancer: number[]
  readonly atoms: number
  readonly groundFormulas: number
  /** Worlds enumerated: the assignments of the unobserved atoms. */
  readonly worlds: number
  readonly logPartition: number
}

/**
 * Exact marginals of the smokers network by enumeration (omai-engine's `mlnExact`), with the friendship relation
 * observed and optional extra evidence on smokes and cancer atoms.
 */
export function smokersMarginals(
  n: number,
  weights: readonly [number, number],
  pairs: readonly (readonly [number, number])[],
  evidence: World = {},
): SmokersMarginals {
  const g = withWeights(groundFor(n), weights)
  const ex = mlnExact(g, { evidence: { ...friendsEvidence(n, pairs), ...evidence } })
  const people = PEOPLE.slice(0, n)
  return {
    people,
    smokes: people.map((p) => ex.marginals[`smokes(${p})`] ?? 0),
    cancer: people.map((p) => ex.marginals[`cancer(${p})`] ?? 0),
    atoms: g.atoms.length,
    groundFormulas: g.formulas.length,
    worlds: ex.worlds,
    logPartition: ex.logPartition,
  }
}
