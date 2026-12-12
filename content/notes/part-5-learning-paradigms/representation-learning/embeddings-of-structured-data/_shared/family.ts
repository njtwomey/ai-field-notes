/**
 * A ten-person family as a knowledge graph, small enough to draw: three generations, parent and grandparent
 * relations, and marriages and siblings for the bilinear models. Includes a two-dimensional TransE fit (omai-engine
 * `trainKg`) and the ranking of a triple by its translational score (omai-engine `kgScore`), raw and filtered.
 */

import { kgScore, trainKg } from 'omai-engine/embedding'
import { keyFromPath } from 'omai-engine/random'

/** A triple (head, relation, tail) as indices. */
export type Triple = readonly [number, number, number]

/** The people, in three generations: Ann and Bob, their children Cara and Dev, Cara's children Eli and Fay; Hana, her children Ivan and Jo, and Ivan's child Kim. */
export const PEOPLE = ['Ann', 'Bob', 'Cara', 'Dev', 'Eli', 'Fay', 'Hana', 'Ivan', 'Jo', 'Kim'] as const

/** Relation names, by index. */
export const RELATIONS = ['parentOf', 'grandparentOf', 'marriedTo', 'siblingOf'] as const

const PARENT: [number, number][] = [
  [0, 2],
  [0, 3],
  [1, 2],
  [1, 3],
  [2, 4],
  [2, 5],
  [6, 7],
  [6, 8],
  [7, 9],
]
const GRANDPARENT: [number, number][] = [
  [0, 4],
  [0, 5],
  [1, 4],
  [1, 5],
  [6, 9],
]
const SPOUSE: [number, number][] = [
  [0, 1],
  [2, 9],
  [3, 8],
]
const SIBLING: [number, number][] = [
  [2, 3],
  [4, 5],
  [7, 8],
]
const both = (pairs: [number, number][]) =>
  pairs.flatMap(([a, b]) => [[a, b] as [number, number], [b, a] as [number, number]])

/** parentOf (relation 0) and grandparentOf (relation 1): 14 triples. */
export const LINEAGE: Triple[] = [
  ...PARENT.map(([h, t]): Triple => [h, 0, t]),
  ...GRANDPARENT.map(([h, t]): Triple => [h, 1, t]),
]

/** parentOf (relation 0), marriedTo (2) and siblingOf (3), the last two stored in both directions: 21 triples. */
export const HOUSEHOLD: Triple[] = [
  ...PARENT.map(([h, t]): Triple => [h, 0, t]),
  ...both(SPOUSE).map(([h, t]): Triple => [h, 2, t]),
  ...both(SIBLING).map(([h, t]): Triple => [h, 3, t]),
]

/** Entity and relation vectors of a two-dimensional translational model. */
export interface Plane {
  readonly entities: [number, number][]
  readonly relations: [number, number][]
}

/**
 * TransE in two dimensions on {@link LINEAGE}: Euclidean distance, margin loss with margin 1, eight corruptions per
 * triple, 400 Adam steps.
 */
export function fitLineage(seed: number): Plane {
  const fit = trainKg(
    {
      heads: LINEAGE.map((x) => x[0]),
      relations: LINEAGE.map((x) => x[1]),
      tails: LINEAGE.map((x) => x[2]),
    },
    PEOPLE.length,
    2,
    {
      model: 'transe',
      dimension: 2,
      loss: 'margin',
      margin: 1,
      negatives: 8,
      norm: 2,
      solver: { kind: 'gradient', learningRate: 0.05, batch: 14, optimiser: { kind: 'adam' } },
      maxSteps: 400,
    },
    keyFromPath(seed, 1),
  )
  const pair = (v: ArrayLike<number>): [number, number] => [v[0] ?? 0, v[1] ?? 0]
  return { entities: fit.entities.map(pair), relations: fit.relations.map(pair) }
}

/** How a triple ranks among all candidate tails for its head and relation. */
export interface TailRanking {
  /** The TransE score `−‖h + r − t‖` of every candidate tail, by entity. */
  readonly scores: number[]
  /** 1 + the number of candidates that score higher. */
  readonly raw: number
  /** The same, not counting other tails that are known to be true. */
  readonly filtered: number
}

/** Rank the true tail of a triple among all entities, raw and filtered by the known triples. */
export function rankTail(plane: Plane, triple: Triple, known: readonly Triple[]): TailRanking {
  const [h, r, t] = triple
  const scores = plane.entities.map((e) => kgScore('transe', plane.entities[h], plane.relations[r], e, 2))
  const trueTails = new Set(known.filter((k) => k[0] === h && k[1] === r && k[2] !== t).map((k) => k[2]))
  const above = scores.map((s, e) => (e !== t && s > scores[t] ? e : -1)).filter((e) => e >= 0)
  return { scores, raw: 1 + above.length, filtered: 1 + above.filter((e) => !trueTails.has(e)).length }
}

/** Filtered mean reciprocal rank and Hits@1 over tail queries for a set of triples. */
export function tailMetrics(plane: Plane, triples: readonly Triple[]): { mrr: number; hits1: number; hits3: number } {
  const ranks = triples.map((x) => rankTail(plane, x, triples).filtered)
  const mean = (f: (r: number) => number) => ranks.reduce((s, r) => s + f(r), 0) / (ranks.length || 1)
  return { mrr: mean((r) => 1 / r), hits1: mean((r) => (r <= 1 ? 1 : 0)), hits3: mean((r) => (r <= 3 ? 1 : 0)) }
}
