/**
 * Poincaré-ball geometry and hyperbolic tree embeddings for the figures of this sub-chapter, as plain arrays for the
 * figures and the stage worker. The methods are omai-engine's: Sarkar's (2011) construction, the distortion of an
 * embedding, the transitive closure, Poincaré embeddings trained by Riemannian SGD (Nickel and Kiela 2017) and their
 * reconstruction scores (`omai-engine/embedding`). Trees and their distances come from `balancedTree`, `rootTree` and
 * `floydWarshall`. Only the drawn geodesic arcs are composed here (see {@link geodesicArc}).
 */

import {
  type Distortion,
  embeddingDistortion,
  type HyperbolicMetric,
  poincareEmbedding as trainPoincare,
  reconstructionScores,
  sarkarEmbedding as sarkar,
  transitiveClosure as closure,
} from 'omai-engine/embedding'
import { balancedTree, floydWarshall, type RootedTree, rootTree } from 'omai-engine/graph'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

export type { Distortion }

const dot = (u: readonly number[], v: readonly number[]) => {
  let s = 0
  for (let i = 0; i < u.length; i++) s += u[i] * v[i]
  return s
}

/**
 * The geodesic between two points of the Poincaré disc, sampled for drawing: an arc of the circle through u and v that
 * meets the unit circle at right angles, or a straight segment when u, v and the origin are collinear. Drawn from the
 * circle's centre and radius, at even steps of angle. The engine's `geodesic` samples at even steps of hyperbolic
 * length, which near the boundary puts all but the middle sample next to the two ends, so a polyline through them cuts
 * the corner of the arc.
 */
export function geodesicArc(u: readonly number[], v: readonly number[], steps = 24): { x: number[]; y: number[] } {
  const cross = u[0] * v[1] - u[1] * v[0]
  const along = (f: (s: number) => [number, number]) => {
    const pts = Array.from({ length: steps }, (_, k) => f(k / (steps - 1)))
    return { x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) }
  }
  if (Math.abs(cross) < 1e-9) return along((s) => [u[0] + s * (v[0] - u[0]), u[1] + s * (v[1] - u[1])])
  const b1 = (1 + dot(u, u)) / 2
  const b2 = (1 + dot(v, v)) / 2
  const cx = (b1 * v[1] - b2 * u[1]) / cross
  const cy = (u[0] * b2 - v[0] * b1) / cross
  const radius = Math.sqrt(Math.max(cx * cx + cy * cy - 1, 0))
  const start = Math.atan2(u[1] - cy, u[0] - cx)
  let sweep = Math.atan2(v[1] - cy, v[0] - cx) - start
  while (sweep > Math.PI) sweep -= 2 * Math.PI
  while (sweep < -Math.PI) sweep += 2 * Math.PI
  return along((s) => [cx + radius * Math.cos(start + s * sweep), cy + radius * Math.sin(start + s * sweep)])
}

/** A rooted tree with its graph distances. */
export interface Tree {
  readonly n: number
  /** The engine's rooted tree (root node 0), for the engine's tree methods. */
  readonly rooted: RootedTree
  /** Parent of each node (−1 for the root, node 0). */
  readonly parent: number[]
  readonly children: number[][]
  readonly depth: number[]
  /** Nodes in breadth-first order. */
  readonly order: number[]
  /** Tree edges (parent, child). */
  readonly edges: [number, number][]
  /** Shortest-path (hop) distances, `[n, n]`. */
  readonly distances: number[][]
}

/** The balanced tree with the given branching factor and depth (omai-engine `balancedTree`), rooted at node 0. */
export function balancedTreeOf(branching: number, depth: number): Tree {
  const g = balancedTree(branching, depth)
  const rooted = rootTree(g, 0)
  const parent = Array.from(rooted.parent)
  return {
    n: g.n,
    rooted,
    parent,
    children: rooted.children.map((c) => [...c]),
    depth: Array.from(rooted.depth),
    order: [...rooted.order],
    edges: parent.flatMap((p, v): [number, number][] => (p < 0 ? [] : [[p, v]])),
    distances: toArray(floydWarshall(g).distance) as number[][],
  }
}

/** Sarkar's construction of a tree in the Poincaré disc with every edge of hyperbolic length tau (engine). */
export function sarkarEmbedding(tree: Tree, tau: number): number[][] {
  return toArray(sarkar(tree.rooted, { tau })) as number[][]
}

/** The average and worst-case distortion of an embedding `z` against graph distances (engine `embeddingDistortion`). */
export function distortion(
  graph: readonly (readonly number[])[],
  z: readonly (readonly number[])[],
  metric: 'poincare' | 'euclidean',
): Distortion {
  return embeddingDistortion(graph as number[][], z as number[][], metric)
}

/** The is-a pairs of a tree's transitive closure: (descendant, ancestor) for every ancestor, and who is related. */
export function transitiveClosure(tree: Tree): { pairs: [number, number][]; related: Set<number>[] } {
  return closure(tree.rooted)
}

/** The geometry a Poincaré-embedding run fits in. */
export type Geometry = 'poincare' | 'euclidean'

/** Settings of {@link poincareEmbedding}. */
export interface PoincareEmbeddingOptions {
  readonly geometry: Geometry
  readonly dimension: number
  readonly epochs: number
  readonly rate: number
  /** Negatives sampled per positive pair, uniformly from the nodes not related to its first node. */
  readonly negatives: number
  /** Epochs at the start run at a tenth of the rate (Nickel and Kiela's burn-in). */
  readonly burnIn: number
  readonly seed: number
}

/**
 * Poincaré embeddings (Nickel and Kiela 2017) of the pairs (u, v) of a relation by the engine's `poincareEmbedding`,
 * with the engine's default of 10 pairs per update (one pair per update, as in the paper, is about six times slower):
 * Riemannian SGD in the Poincaré ball (`geometry: 'poincare'`) or plain SGD with
 * the Euclidean distance (`'euclidean'`). Points start uniform in (−0.001, 0.001). `onEpoch` sees the points and the
 * mean loss after every epoch (epoch 0 is the start, with loss NaN).
 */
export function poincareEmbedding(
  n: number,
  pairs: readonly (readonly [number, number])[],
  options: PoincareEmbeddingOptions,
  onEpoch: (epoch: number, z: number[][], loss: number) => void,
): number[][] {
  const { geometry } = options
  const result = trainPoincare(
    pairs,
    n,
    {
      geometry,
      dimension: options.dimension,
      epochs: options.epochs,
      rate: options.rate,
      negatives: options.negatives,
      burnIn: options.burnIn,
    },
    keyFromPath(options.seed, geometry === 'poincare' ? 1 : 2),
    (epoch, z, loss) => onEpoch(epoch, toArray(z) as number[][], epoch === 0 ? Number.NaN : loss),
  )
  return toArray(result.embedding) as number[][]
}

/**
 * How well an embedding reconstructs a relation (Nickel and Kiela's reconstruction scores, engine
 * `reconstructionScores`): the mean rank of each related node among the node's unrelated ones by distance (1 is best),
 * and the mean average precision of ranking all other nodes by distance with the related ones as positives.
 */
export function reconstruction(
  z: readonly (readonly number[])[],
  related: readonly Set<number>[],
  metric: HyperbolicMetric,
): { meanRank: number; map: number } {
  return reconstructionScores(z as number[][], related, metric)
}
