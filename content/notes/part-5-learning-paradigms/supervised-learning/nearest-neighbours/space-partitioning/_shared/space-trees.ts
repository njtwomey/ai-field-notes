/**
 * Space-partitioning trees in the plane as the space-partitioning figures build and search them: the k-d tree and the
 * ball tree (median splits on the coordinate of largest spread), the vantage-point tree (the point farthest from the
 * node's centroid as vantage point, a median split of the distances from it, and each child's shell of distances), and
 * an exact k-nearest-neighbour query by depth-first branch and bound that records every node visit with its lower
 * bound, its action (descend, scan or prune) and the k-th best distance after it.
 *
 * The k-d and ball trees are omai-engine's (`kdTree`, `ballTree` of numerics/spatial); the split coordinate and
 * value of each split are recovered from the node's box and its right child. The vantage-point tree and the
 * visit-by-visit query stand in for missing engine functions (OMAI_ENGINE_GAPS.md LT-6): omai-engine's `vpTree`
 * chooses its vantage point differently (farthest from the node's first point, kept out of both children) and keeps no
 * shells, and its query log lists the visited and pruned nodes without their order, bounds or the k-th best distance.
 * Distances are omai-engine's Euclidean `metricFunction`.
 */
import { metricFunction } from 'omai-engine/numerics/geometry'
import { ballTree, kdTree, type SpatialTree } from 'omai-engine/numerics/spatial'

export type SpaceTreeKind = 'kd-tree' | 'ball-tree' | 'vp-tree'

/** One node: its points, children (−1 at a leaf), depth and what its split and bound need. */
export interface SpaceTreeNode {
  /** The indices of the node's points. */
  readonly points: readonly number[]
  readonly left: number
  readonly right: number
  readonly depth: number
  /** k-d and ball trees: the coordinate split (−1 at a leaf and in a vantage-point tree). */
  readonly dim: number
  /** The split value (k-d and ball trees) or the median distance μ from the vantage point; NaN at a leaf. */
  readonly split: number
  /** k-d tree: the corners of the box of the node's points. */
  readonly lower?: readonly number[]
  readonly upper?: readonly number[]
  /** Ball tree: the centroid of the node's points and the radius that covers them. */
  readonly centre?: readonly number[]
  readonly radius?: number
  /** Vantage-point tree: the vantage point's index (internal nodes). */
  readonly vantage?: number
  /** Vantage-point tree: the parent's vantage point and the shell [lo, hi] of distances from it holding the points. */
  readonly anchor?: readonly number[]
  readonly shell?: readonly [number, number]
}

/** A tree over n points in the plane, node 0 the root, children after their parent (left subtree first). */
export interface SpaceTree {
  readonly kind: SpaceTreeKind
  readonly n: number
  /** The points, row-major n × 2. */
  readonly data: Float64Array
  readonly nodes: readonly SpaceTreeNode[]
}

const D = 2
const dist = metricFunction('euclidean', D)

/** An omai-engine k-d or ball tree as nodes with their split coordinate and value. */
function fromEngine(kind: 'kd-tree' | 'ball-tree', tree: SpatialTree, data: Float64Array): SpaceTree {
  const nodes = tree.nodes.map((nd): SpaceTreeNode => {
    const [left = -1, right = -1] = nd.children
    let dim = -1
    let split = Number.NaN
    if (left >= 0) {
      // The coordinate of largest spread over the node's points (the first of ties), split at the median: the least
      // value of that coordinate in the right child.
      const lo = [Infinity, Infinity]
      const hi = [-Infinity, -Infinity]
      for (const i of nd.points)
        for (let c = 0; c < D; c++) {
          lo[c] = Math.min(lo[c], data[i * D + c])
          hi[c] = Math.max(hi[c], data[i * D + c])
        }
      dim = hi[1] - lo[1] > hi[0] - lo[0] ? 1 : 0
      split = Math.min(...tree.nodes[right].points.map((i) => data[i * D + dim]))
    }
    const shape =
      kind === 'kd-tree'
        ? { lower: nd.bounds.lo, upper: nd.bounds.hi }
        : { centre: nd.bounds.centre, radius: nd.bounds.radius }
    return { points: nd.points, left, right, depth: nd.depth, dim, split, ...shape }
  })
  return { kind, n: tree.size, data, nodes }
}

/**
 * The vantage-point tree: at a node of more than `leafSize` points, the vantage point is the point farthest from the
 * centroid (ties to the smaller index); the points are sorted by distance from it (ties by index) and split at the
 * median distance μ, the inner half (vantage point included) left. Each child keeps its parent's vantage point and the
 * shell of distances from it that holds its points.
 */
function vantagePointTree(data: Float64Array, n: number, leafSize: number): SpaceTree {
  const nodes: SpaceTreeNode[] = []
  const make = (points: number[], depth: number, anchor?: number[], shell?: [number, number]): number => {
    const id = nodes.length
    nodes.push(null as unknown as SpaceTreeNode)
    const shape = anchor ? { anchor, shell } : {}
    if (points.length <= leafSize) {
      nodes[id] = { points, left: -1, right: -1, depth, dim: -1, split: Number.NaN, ...shape }
      return id
    }
    const centre = [0, 0]
    for (const i of points) for (let c = 0; c < D; c++) centre[c] += data[i * D + c] / points.length
    let v = points[0]
    let far = -1
    for (const i of points) {
      const r = dist(centre, 0, data, i * D)
      if (r > far || (r === far && i < v)) [far, v] = [r, i]
    }
    const vp = [data[v * D], data[v * D + 1]]
    const from = new Map(points.map((i) => [i, dist(vp, 0, data, i * D)]))
    const sorted = [...points].sort((a, b) => from.get(a)! - from.get(b)! || a - b)
    const mid = Math.floor(sorted.length / 2)
    const mu = from.get(sorted[mid])!
    const inner = sorted.slice(0, mid)
    const outer = sorted.slice(mid)
    const shellOf = (part: number[]): [number, number] => [from.get(part[0])!, from.get(part[part.length - 1])!]
    const left = make(inner, depth + 1, vp, shellOf(inner))
    const right = make(outer, depth + 1, vp, shellOf(outer))
    nodes[id] = { points, left, right, depth, dim: -1, split: mu, vantage: v, ...shape }
    return id
  }
  if (n > 0)
    make(
      Array.from({ length: n }, (_, i) => i),
      0,
    )
  return { kind: 'vp-tree', n, data, nodes }
}

/** A tree of the given kind over the rows (points in the plane), with leaves of at most `leafSize` points. */
export function buildSpaceTree(kind: SpaceTreeKind, rows: readonly (readonly number[])[], leafSize: number): SpaceTree {
  const data = Float64Array.from(rows.flatMap((r) => [r[0], r[1]]))
  if (kind === 'vp-tree') return vantagePointTree(data, rows.length, leafSize)
  const x = rows.map((r) => [r[0], r[1]])
  return fromEngine(kind, (kind === 'kd-tree' ? kdTree : ballTree)(x, { leafSize }), data)
}

/**
 * A lower bound on the distance from q to any point of a node: to its box (k-d), to its ball's surface (ball), or to
 * its shell about the parent's vantage point, max(0, lo − s, s − hi) for s the distance from q to that point (0 at the
 * root of a vantage-point tree).
 */
export function nodeLowerBound(tree: SpaceTree, id: number, q: readonly number[]): number {
  const nd = tree.nodes[id]
  if (tree.kind === 'vp-tree') {
    if (!nd.anchor || !nd.shell) return 0
    const s = dist(q, 0, nd.anchor, 0)
    return Math.max(0, nd.shell[0] - s, s - nd.shell[1])
  }
  if (tree.kind === 'ball-tree') return Math.max(0, dist(q, 0, nd.centre!, 0) - nd.radius!)
  let s = 0
  for (let c = 0; c < D; c++) {
    const g = Math.max(0, nd.lower![c] - q[c], q[c] - nd.upper![c])
    s += g * g
  }
  return Math.sqrt(s)
}

/** One visit of the search: the node, its lower bound, what the search did, and the k-th best distance after it. */
export interface TreeVisit {
  readonly node: number
  readonly bound: number
  readonly action: 'descend' | 'scan' | 'prune'
  readonly worst: number
}

/** The k nearest points (nearest first, ties to the smaller index), the distances computed, and every visit. */
export interface TreeQueryResult {
  readonly indices: number[]
  readonly distances: number[]
  readonly distanceEvaluations: number
  readonly visits: TreeVisit[]
}

/**
 * The exact k nearest points of the tree to q by depth-first branch and bound: a node whose bound exceeds the k-th best
 * distance so far is pruned with its subtree, a leaf's points are scanned, and an internal node's children are visited
 * nearer bound first.
 */
export function treeQuery(tree: SpaceTree, q: readonly number[], k: number): TreeQueryResult {
  const indices: number[] = []
  const distances: number[] = []
  const worst = () => (indices.length < k ? Infinity : distances[k - 1])
  const offer = (index: number, d: number) => {
    if (indices.length >= k && (d > distances[k - 1] || (d === distances[k - 1] && index > indices[k - 1]))) return
    let r = indices.length
    while (r > 0 && (distances[r - 1] > d || (distances[r - 1] === d && indices[r - 1] > index))) r--
    indices.splice(r, 0, index)
    distances.splice(r, 0, d)
    if (indices.length > k) {
      indices.pop()
      distances.pop()
    }
  }
  const visits: TreeVisit[] = []
  let evaluations = 0
  const visit = (id: number, bound: number) => {
    if (bound > worst()) {
      visits.push({ node: id, bound, action: 'prune', worst: worst() })
      return
    }
    const nd = tree.nodes[id]
    if (nd.left < 0) {
      for (const j of nd.points) {
        offer(j, dist(q, 0, tree.data, j * D))
        evaluations++
      }
      visits.push({ node: id, bound, action: 'scan', worst: worst() })
      return
    }
    visits.push({ node: id, bound, action: 'descend', worst: worst() })
    const bl = nodeLowerBound(tree, nd.left, q)
    const br = nodeLowerBound(tree, nd.right, q)
    if (bl <= br) {
      visit(nd.left, bl)
      visit(nd.right, br)
    } else {
      visit(nd.right, br)
      visit(nd.left, bl)
    }
  }
  if (tree.nodes.length > 0) visit(0, nodeLowerBound(tree, 0, q))
  return { indices, distances, distanceEvaluations: evaluations, visits }
}
