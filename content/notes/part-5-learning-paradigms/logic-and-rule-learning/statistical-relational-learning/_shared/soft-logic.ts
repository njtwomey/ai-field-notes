/**
 * A small voting example of probabilistic soft logic, composed from omai-engine calls: the weighted rules are grounded
 * into hinge potentials by `groundSoftLogic` (Łukasiewicz distances to satisfaction over truth values in [0, 1]), and
 * MAP inference is `hingeMrfMap`, a linear program for linear hinges and a convex quadratic program for squared ones.
 */
import { groundSoftLogic, hingeMrfMap, type GroundPotential } from 'omai-engine/logic'

/** The people of the voting chain, in order; the first and last are observed. */
export const VOTERS = ['anna', 'bob', 'chris', 'dan', 'emma'] as const
/** Friendship strengths along the chain: anna–bob, bob–chris, chris–dan, dan–emma. */
export const TIES = [1, 0.8, 0.6, 1] as const
/** The unknown voters, in the order of the MAP truth values. */
const UNKNOWN = VOTERS.slice(1, -1).map((name) => `votes(${name})`)

export interface VotingInput {
  /** Observed truth of votes(anna, p) and votes(emma, p). */
  readonly first: number
  readonly last: number
  /** Weight of friends(A, B) ∧ votes(A, P) → votes(B, P), and of the prior ¬votes(B, P). */
  readonly wFriends: number
  readonly wPrior: number
  readonly squared: boolean
}

/**
 * The ground hinge potentials of the voting chain. The rule friends(A, B) ∧ votes(A) → votes(B) grounds along each
 * friendship in both directions, with distance to satisfaction max(0, friends + votes(A) − 1 − votes(B)); the prior
 * ¬votes(B) has distance votes(B) for each unknown voter. Friendships are a closed predicate (absent pairs are false),
 * so ground rules that no truth values can violate are dropped. Bob, chris and dan are the unknowns, in that order.
 */
export function votingPotentials(v: VotingInput): GroundPotential[] {
  const evidence: Record<string, number> = {
    [`votes(${VOTERS[0]})`]: v.first,
    [`votes(${VOTERS[VOTERS.length - 1]})`]: v.last,
  }
  TIES.forEach((tie, k) => {
    evidence[`friends(${VOTERS[k]},${VOTERS[k + 1]})`] = tie
    evidence[`friends(${VOTERS[k + 1]},${VOTERS[k]})`] = tie
  })
  const g = groundSoftLogic(
    [
      { weight: v.wFriends, rule: 'friends(A, B) & votes(A) -> votes(B)', squared: v.squared },
      { weight: v.wPrior, rule: '-> ~votes(B)', squared: v.squared },
    ],
    [...VOTERS],
    evidence,
    { closed: ['friends'] },
  )
  // Renumber the unknowns into the chain's order (the grounding numbers them as it meets them).
  const position = g.atoms.map((atom) => UNKNOWN.indexOf(atom))
  return g.potentials.map((p) => ({ ...p, terms: p.terms.map(([i, a]) => [position[i] ?? -1, a] as const) }))
}

/** MAP truth values of every voter (observed ones included), the objective and the potentials' distances. */
export function votingMap(v: VotingInput) {
  const potentials = votingPotentials(v)
  const map = hingeMrfMap(UNKNOWN.length, potentials)
  return { truth: [v.first, ...map.y, v.last], objective: map.objective, potentials, distances: map.distances }
}

/** MAP truth values of the three unknown voters as the prior weight runs over a grid. */
export function sweepPrior(v: VotingInput, grid: readonly number[]): number[][] {
  const rows = grid.map((wPrior) => votingMap({ ...v, wPrior }).truth.slice(1, 4))
  return [0, 1, 2].map((k) => rows.map((r) => r[k] ?? 0))
}
