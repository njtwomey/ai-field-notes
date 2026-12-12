/**
 * The cost of DBSCAN's range queries, measured with omai-engine's KD tree: `kdTree` (its `query` for the core
 * distances, its logged `queryRadius` for the distance evaluations) on Gaussian blobs at a fixed density
 * (`makeBlobs`) or on a uniform cube (`Generator.uniform`). A brute-force range query computes all n distances, so
 * its cost per point is n and needs no run.
 */
import { makeBlobs } from 'omai-engine/datasets'
import { kdTree } from 'omai-engine/numerics/spatial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

export type CostData = 'blobs' | 'uniform'

export const COST_DATA_OPTIONS = [
  { value: 'blobs', label: 'Gaussian blobs' },
  { value: 'uniform', label: 'uniform cube' },
] as const satisfies readonly { value: CostData; label: string }[]

/** The dimensions offered by the figure. */
export const COST_DIMS = [2, 4, 8, 16]

/** The data set sizes of the study. */
export const COST_SIZES = [125, 250, 500, 1000, 2000]

/** Points per KD-tree leaf: a query computes the distance to every point of each leaf it enters. */
export const LEAF_SIZE = 16

/**
 * n points in d dimensions at a density that does not change with n. Blobs: one Gaussian blob (sd 1) per 100 points,
 * centres uniform in a box of half-width 4 m^(1/d) for m blobs. Uniform: a cube of side n^(1/d), so of volume n.
 */
export function costData(kind: CostData, n: number, d: number, seed: number): number[][] {
  if (kind === 'blobs') {
    const m = Math.max(1, Math.round(n / 100))
    const g = makeBlobs(keyFromPath(7, d, n, seed), { n, centers: m, nFeatures: d, sd: 1, boxSize: 4 * m ** (1 / d) })
    return toArray(g.data.x) as number[][]
  }
  const side = n ** (1 / d)
  const u = toFlat(new Generator(keyFromPath(8, d, n, seed)).uniform([n, d]))
  return Array.from({ length: n }, (_, i) => Array.from(u.slice(i * d, (i + 1) * d), (v) => v * side))
}

/** What the range queries of one DBSCAN run cost, per point. */
export interface RangeCost {
  /** The radius used: the median core distance. */
  readonly eps: number
  /** Distance evaluations of one KD-tree range query, on average. */
  readonly tree: number
  /** Points returned by one range query (itself included), on average. */
  readonly neighbours: number
}

/**
 * One range query per point through a KD tree, as DBSCAN makes them. ε is the median core distance (the distance to
 * the minPts-th nearest point, itself included), so about half of the points are core points at every size and
 * dimension.
 */
export function rangeQueryCost(x: number[][], minPts: number): RangeCost {
  const n = x.length
  const tree = kdTree(x, { leafSize: LEAF_SIZE })
  const k = Math.min(minPts, n)
  const core = (toArray(tree.query(x, k).distances) as number[][]).map((r) => r[k - 1]).sort((a, b) => a - b)
  const eps = core[Math.floor(n / 2)]
  const { indices, logs } = tree.queryRadius(x, eps, { log: true })
  const evaluations = (logs ?? []).reduce((s, l) => s + l.distanceEvaluations, 0)
  const found = indices.reduce((s, r) => s + r.length, 0)
  return { eps, tree: evaluations / n, neighbours: found / n }
}

export interface CostInput {
  readonly kind: CostData
  readonly d: number
  readonly minPts: number
}

export interface CostResult {
  readonly sizes: number[]
  /** KD-tree distance evaluations per range query, by size. */
  readonly tree: number[]
  /** Brute-force distance evaluations per range query: n. */
  readonly brute: number[]
  /** Points returned per range query, by size. */
  readonly neighbours: number[]
  /** The radius used, by size. */
  readonly eps: number[]
}

/** The cost of DBSCAN's range queries at each size of {@link COST_SIZES}. */
export function rangeQueryStudy(input: CostInput, progress: (fraction: number) => void = () => {}): CostResult {
  const tree: number[] = []
  const neighbours: number[] = []
  const eps: number[] = []
  COST_SIZES.forEach((n, i) => {
    const cost = rangeQueryCost(costData(input.kind, n, input.d, 0), input.minPts)
    tree.push(cost.tree)
    neighbours.push(cost.neighbours)
    eps.push(cost.eps)
    progress((i + 1) / COST_SIZES.length)
  })
  return { sizes: COST_SIZES, tree, brute: COST_SIZES.slice(), neighbours, eps }
}
