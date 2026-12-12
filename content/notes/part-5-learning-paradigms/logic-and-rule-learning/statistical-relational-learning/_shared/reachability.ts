/**
 * ProbLog reachability on a small probabilistic graph, on omai-engine's ProbLog (`successProbability`): the query's
 * probability and its proofs, the worlds that prove it (enumerated, as a check of the distribution semantics), and the
 * probability as a function of one edge's probability. Used by the probabilistic-logic-programming figure.
 */
import { successProbability, type ProbabilisticProgram } from 'omai-engine/logic'

/** A directed edge with the probability that it is present. */
export interface Edge {
  readonly from: string
  readonly to: string
  readonly p: number
}

/** The reachability rules: an edge is a path, and an edge followed by a path is a path. */
export const PATH_RULES = ['path(X,Y) :- edge(X,Y)', 'path(X,Y) :- edge(X,Z), path(Z,Y)'] as const

export const edgeAtom = (e: Pick<Edge, 'from' | 'to'>) => `edge(${e.from},${e.to})`

/** The ProbLog program of a probabilistic graph: one probabilistic fact per edge, and the path rules. */
export function graphProgram(edges: readonly Edge[]): ProbabilisticProgram {
  return { facts: edges.map((e) => [e.p, edgeAtom(e)] as const), certain: [], rules: [...PATH_RULES] }
}

/** One proof: the edges it uses (by index) and the probability that all of them are present. */
export interface Proof {
  readonly edges: number[]
  readonly probability: number
}

export interface Reachability {
  /** The success probability of the query, by the engine's weighted model counting. */
  readonly probability: number
  readonly proofs: Proof[]
  /** The sum of the proofs' probabilities: the probability only when the proofs are mutually exclusive. */
  readonly proofSum: number
  /** The probability of the most probable proof: a lower bound. */
  readonly bestProof: number
  /** Worlds (subsets of edges) in all, and those in which some proof holds, with their total probability. */
  readonly worlds: number
  readonly provingWorlds: number
  readonly enumerated: number
}

/** The query `path(from, to)` on a probabilistic graph: exact probability, proofs, and the check by enumeration. */
export function reachability(edges: readonly Edge[], from: string, to: string): Reachability {
  const result = successProbability(graphProgram(edges), `path(${from},${to})`)
  const index = new Map(edges.map((e, i) => [edgeAtom(e), i]))
  const proofs: Proof[] = result.proofs.map((p) => ({
    edges: p.facts.map((f) => index.get(f) ?? -1),
    probability: p.probability,
  }))
  // Enumerate every world: a world proves the query when it contains every edge of some proof.
  const m = edges.length
  let provingWorlds = 0
  let enumerated = 0
  for (let w = 0; w < 1 << m; w++) {
    if (!proofs.some((p) => p.edges.every((k) => (w >> k) & 1))) continue
    provingWorlds += 1
    let pw = 1
    for (let k = 0; k < m; k++) pw *= (w >> k) & 1 ? (edges[k]?.p ?? 0) : 1 - (edges[k]?.p ?? 0)
    enumerated += pw
  }
  return {
    probability: result.probability,
    proofs,
    proofSum: proofs.reduce((s, p) => s + p.probability, 0),
    bestProof: proofs.reduce((s, p) => Math.max(s, p.probability), 0),
    worlds: 1 << m,
    provingWorlds,
    enumerated,
  }
}

/** The query's probability, the proof sum and the best proof as one edge's probability runs over a grid. */
export function sweepEdge(edges: readonly Edge[], k: number, from: string, to: string, grid: readonly number[]) {
  const at = grid.map((p) =>
    reachability(
      edges.map((e, i) => (i === k ? { ...e, p } : e)),
      from,
      to,
    ),
  )
  return {
    probability: at.map((r) => r.probability),
    proofSum: at.map((r) => r.proofSum),
    bestProof: at.map((r) => r.bestProof),
  }
}
