/**
 * Similarity graphs of graph-based semi-supervised learning, composed from engine calls: which pairs of points are
 * joined (the full graph, the symmetrised or mutual k-nearest-neighbour graph, the ε-ball graph, a greedy b-matching;
 * von Luxburg 2007, §2.2; Jebara, Wang and Chang 2009) and what weight an edge carries (1, or the heat kernel
 * exp(−d²/2σ²)).
 */
import { cdist } from 'omai-engine/numerics/geometry'
import { toDense } from 'omai-engine/numerics/sparse'
import { kNeighboursGraph, radiusNeighboursGraph } from 'omai-engine/numerics/spatial'
import { foldIn, type Key, permutation } from 'omai-engine/random'
import { exp, eye, maximum, minimum, mul, ones, sub, tensor, toFlat, transpose, type Value } from 'omai-engine/tensor'

/** Which pairs of points are joined. */
export type NeighbourhoodRule =
  | { kind: 'full' }
  | { kind: 'knn'; k: number }
  | { kind: 'mutual-knn'; k: number }
  | { kind: 'epsilon'; epsilon: number }
  | { kind: 'b-matching'; b: number }

/** The weight of an edge: 1, or the heat kernel of its length with bandwidth σ. */
export type EdgeWeighting = { kind: 'binary' } | { kind: 'heat'; sigma: number }

/** One undirected edge (from < to), the distance between its ends and its weight. */
export interface GraphEdge {
  readonly from: number
  readonly to: number
  readonly distance: number
  readonly weight: number
}

/** The 0/1 mask [n, n] of the pairs a rule joins (symmetric, zero diagonal). */
function joinMask(rows: number[][], distance: Value, rule: NeighbourhoodRule): Value {
  const n = rows.length
  const offDiagonal = sub(ones([n, n]), eye(n))
  if (rule.kind === 'full') return offDiagonal
  if (rule.kind === 'knn' || rule.kind === 'mutual-knn') {
    const k = Math.min(rule.k, n - 1)
    const a = toDense(kNeighboursGraph(rows, k))
    return rule.kind === 'knn' ? maximum(a, transpose(a)) : minimum(a, transpose(a))
  }
  if (rule.kind === 'epsilon') return toDense(radiusNeighboursGraph(rows, rule.epsilon))
  // Greedy b-matching: the pairs in order of length (ties to the smaller indices), each kept while both of its ends
  // have fewer than b edges.
  const d = toFlat(distance)
  const pairs: [number, number][] = []
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) pairs.push([i, j])
  pairs.sort((p, q) => d[p[0] * n + p[1]] - d[q[0] * n + q[1]] || p[0] - q[0] || p[1] - q[1])
  const degree = new Array<number>(n).fill(0)
  const mask = new Float64Array(n * n)
  for (const [i, j] of pairs) {
    if (degree[i] >= rule.b || degree[j] >= rule.b) continue
    degree[i]++
    degree[j]++
    mask[i * n + j] = 1
    mask[j * n + i] = 1
  }
  return tensor(Array.from({ length: n }, (_, i) => Array.from(mask.subarray(i * n, (i + 1) * n))))
}

/**
 * A neighbourhood graph on points: its affinity W (n × n, symmetric, zero diagonal), its undirected edges in
 * row-major order with their lengths and weights, and the number of edges at each node.
 */
export function neighbourhoodGraph(rows: number[][], rule: NeighbourhoodRule, weighting: EdgeWeighting) {
  const n = rows.length
  const distance = cdist(rows, rows)
  const mask = joinMask(rows, distance, rule)
  const weight =
    weighting.kind === 'binary' ? mask : mul(mask, exp(mul(mul(distance, distance), -1 / (2 * weighting.sigma ** 2))))
  const m = toFlat(mask)
  const d = toFlat(distance)
  const w = toFlat(weight)
  const edges: GraphEdge[] = []
  const counts = new Array<number>(n).fill(0)
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++)
      if (m[i * n + j] > 0) {
        edges.push({ from: i, to: j, distance: d[i * n + j], weight: w[i * n + j] })
        counts[i]++
        counts[j]++
      }
  return { affinity: weight, edges, counts }
}

/**
 * The Gaussian affinity exp(−γ‖xᵢ − xⱼ‖²) with a zero diagonal, kept only on the symmetrised k-nearest-neighbour
 * graph when `neighbours` is positive (the full graph otherwise).
 */
export function pointAffinity(rows: number[][], options: { gamma: number; neighbours?: number }): Value {
  const d2 = cdist(rows, rows, 'sqeuclidean')
  const k = options.neighbours ?? 0
  const mask = joinMask(rows, d2, k > 0 ? { kind: 'knn', k } : { kind: 'full' })
  return mul(mask, exp(mul(d2, -options.gamma)))
}

/**
 * A labelled set of `perClass` points of each class, chosen at random (fewer when a class is smaller): the label of
 * every point (`-1` for the unlabelled ones), the labelled and the unlabelled points in increasing order.
 */
export function labelPerClass(y: readonly number[], perClass: number, key: Key) {
  const classes = [...new Set(y)].sort((a, b) => a - b)
  const labelled = classes
    .flatMap((c, k) => {
      const members = y.flatMap((v, i) => (v === c ? [i] : []))
      const order = toFlat(permutation(foldIn(key, k), members.length))
      return order.slice(0, perClass).map((j) => members[j])
    })
    .sort((a, b) => a - b)
  const chosen = new Set(labelled)
  return {
    labels: y.map((v, i) => (chosen.has(i) ? v : -1)),
    labelled,
    unlabelled: y.map((_, i) => i).filter((i) => !chosen.has(i)),
  }
}
