/**
 * Poincaré-ball geometry and hyperbolic tree embeddings for the figures of this sub-chapter, as plain arrays for the
 * figures and the stage worker. The methods are omai-engine's: Sarkar's (2011) construction, the Euclidean distortion, the transitive closure, Poincaré embeddings trained by Riemannian SGD
 * (Nickel and Kiela 2017) and their reconstruction scores (`omai-engine/embedding`). Trees and their distances come
 * from `balancedTree`, `rootTree` and `floydWarshall`.
 *
 * The Poincaré distance of the distortion figure and the drawn geodesic arcs stay composed here: the engine's `poincareDistance` floors the product
 * (1 − ‖u‖²)(1 − ‖v‖²) at 1e-15, so it underestimates the distance between points whose gaps to the boundary multiply
 * to less than that (from τ · depth ≈ 17 in Sarkar's construction), while the figure shows the loss of precision only
 * where 64-bit floats run out, near τ · depth = 40 (OMAI_ENGINE_GAPS.md, omai-0.1.14 integration: :repr).
 */

import {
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

const dot = (u: readonly number[], v: readonly number[]) => {
  let s = 0
  for (let i = 0; i < u.length; i++) s += u[i] * v[i]
  return s
}

/**
 * The Poincaré distance arcosh(1 + 2‖u − v‖² / ((1 − ‖u‖²)(1 − ‖v‖²))) of two points of the disc, with the denominator
 * floored only at 1e-300 (see the header).
 */
export function poincareDistance(u: readonly number[], v: readonly number[]): number {
  let d2 = 0
  for (let i = 0; i < u.length; i++) d2 += (u[i] - v[i]) ** 2
  return Math.acosh(1 + (2 * d2) / Math.max((1 - dot(u, u)) * (1 - dot(v, v)), 1e-300))
}

/**
 * The geodesic between two points of the Poincaré disc, sampled for drawing: an arc of the circle through u and v that
 * meets the unit circle at right angles, or a straight segment when u, v and the origin are collinear. Drawn from the
 * circle's centre and radius rather than by the engine's `geodesic`, which returns NaN for points within about 4e-14 of
 * the boundary, where the deep leaves of Sarkar's construction sit (see the header).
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

/** How far an embedding's distances are from the graph's, over all pairs. */
export interface Distortion {
  /** Mean of |s d_E / d_G − 1| at the scale s that best fits the ratios d_E / d_G in least squares. */
  readonly average: number
  /** Worst-case distortion: the largest ratio d_E / d_G over the smallest (1 for an exact embedding up to scale). */
  readonly worst: number
}

/**
 * The average and worst-case distortion of an embedding `z` against graph distances (Sala et al. 2018): the engine's
 * `embeddingDistortion` in the plane, and the same ratios from {@link poincareDistance} in the disc.
 */
export function distortion(
  graph: readonly (readonly number[])[],
  z: readonly (readonly number[])[],
  metric: 'poincare' | 'euclidean',
): Distortion {
  if (metric === 'euclidean') return embeddingDistortion(graph as number[][], z as number[][], 'euclidean')
  const ratios: number[] = []
  for (let i = 0; i < z.length; i++)
    for (let j = i + 1; j < z.length; j++) if (graph[i][j] > 0) ratios.push(poincareDistance(z[i], z[j]) / graph[i][j])
  const s1 = ratios.reduce((a, r) => a + r, 0)
  const s2 = ratios.reduce((a, r) => a + r * r, 0)
  const scale = s2 > 0 ? s1 / s2 : 1
  const average = ratios.length > 0 ? ratios.reduce((a, r) => a + Math.abs(scale * r - 1), 0) / ratios.length : 0
  const lo = Math.min(...ratios)
  return { average, worst: lo > 0 ? Math.max(...ratios) / lo : Number.POSITIVE_INFINITY }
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
