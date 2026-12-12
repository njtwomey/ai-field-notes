import {
  copheneticDistances,
  cutTree,
  dendrogram as dendrogramLayout,
  linkageMatrix,
  type Merge as LinkageRow,
} from 'omai-engine/cluster'
import { squareform } from 'omai-engine/numerics/geometry'
import { toFlat } from 'omai-engine/tensor'

export type Linkage = 'single' | 'complete' | 'average' | 'ward'

/** One merge: clusters `a` and `b` (ids below n are points, id n + m is the cluster made by merge m). */
export type Merge = { a: number; b: number; height: number; size: number }

/** Agglomerative clustering of points in any dimension (omai's linkage matrix, in SciPy's format). */
export function agglomerate(points: readonly (readonly number[])[], linkage: Linkage): Merge[] {
  if (points.length < 2) return []
  return linkageMatrix(points, linkage).map(([a, b, height, size]) => ({ a, b, height, size }))
}

const rows = (merges: Merge[]): LinkageRow[] => merges.map((m) => [m.a, m.b, m.height, m.size])

/** Cluster labels after applying every merge at or below `height` (omai). */
export function cut(n: number, merges: Merge[], height: number): number[] {
  if (merges.length === 0) return Array.from({ length: n }, (_, i) => i)
  return cutTree(rows(merges), n, { height })
}

/** Cluster labels for exactly `k` clusters (omai). */
export function cutK(n: number, merges: Merge[], k: number): number[] {
  if (merges.length === 0) return Array.from({ length: n }, (_, i) => i)
  return cutTree(rows(merges), n, { nClusters: k })
}

/** Cophenetic distances as a flat n × n matrix: the height of the merge that first joins each pair (omai). */
export function cophenetic(n: number, merges: Merge[]): Float64Array {
  if (merges.length === 0) return new Float64Array(n * n)
  return Float64Array.from(toFlat(squareform(copheneticDistances(rows(merges), n))))
}

/**
 * Dendrogram as one polyline: a depth-first tour that retraces each vertical on the way back, so the retraced parts
 * are invisible and no breaks are needed. Leaves sit at x = 0, 1, … in omai's leaf order and at height 0; each merge
 * sits at the x position omai's layout gives it.
 */
export function dendrogram(n: number, merges: Merge[]): { x: number[]; y: number[] } {
  const layout = dendrogramLayout(rows(merges), n)
  const pos = new Array<number>(2 * n - 1).fill(0)
  layout.leaves.forEach((leaf, i) => (pos[leaf] = i))
  layout.links.forEach((link, t) => (pos[n + t] = link.x))
  const height = (id: number) => (id < n ? 0 : merges[id - n].height)
  const root = 2 * n - 2
  const x: number[] = []
  const y: number[] = []
  const emit = (px: number, py: number) => {
    x.push(px)
    y.push(py)
  }
  const tour = (id: number) => {
    const h = height(id)
    emit(pos[id], h)
    if (id < n) return
    const { a, b } = merges[id - n]
    emit(pos[a], h)
    tour(a)
    emit(pos[a], h)
    emit(pos[b], h)
    tour(b)
    emit(pos[b], h)
    emit(pos[id], h)
  }
  tour(root)
  return { x, y }
}
