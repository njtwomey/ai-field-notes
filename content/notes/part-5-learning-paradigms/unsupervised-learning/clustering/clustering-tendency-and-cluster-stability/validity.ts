/**
 * Checks on an agglomerative clustering that separate cluster structure from noise: merge-height jumps, cophenetic
 * correlation, the gap statistic with the same linkage on the reference data (engine `gapStatistic`), and cluster-wise
 * subsample stability (Hennig 2007, engine `clusterwiseStability`). Both engine methods take the tree's cut as their
 * clusterer; the trees are cached by the rows they were built on, so a drag of the cut re-cuts the trees of the
 * reference sets and subsamples instead of rebuilding them.
 */
import {
  type Clusterer,
  clusterwiseStability,
  copheneticCorrelation as linkageCopheneticCorrelation,
  gapStatistic,
} from 'omai-engine/cluster'
import type { Key } from 'omai-engine/random'
import { agglomerate, cutK, type Linkage, type Merge } from '../_shared/agglomerate'
import type { Rows } from '../_shared/tendency'

/** Ratio of the first merge height above a k-cluster cut to the last one below it. NaN when k is 1 or n. */
export function jumpRatio(merges: Merge[], k: number): number {
  const n = merges.length + 1
  if (k < 2 || k >= n) return NaN
  const below = merges[n - k - 1].height
  const above = merges[n - k].height
  return below > 0 ? above / below : Infinity
}

/** Pearson correlation between original (Euclidean) and cophenetic distances over all pairs (omai). */
export function copheneticCorrelation(x: Rows, merges: Merge[]): number {
  return linkageCopheneticCorrelation(
    x,
    merges.map((m) => [m.a, m.b, m.height, m.size]),
  )
}

/**
 * The k-cluster cut of the tree of the rows given, with one linkage. Trees are cached by the rows' values (the engine
 * draws the same reference sets and subsamples from the same key on every call), at most `limit` of them.
 */
export function treeClusterer(linkage: Linkage, limit = 64): Clusterer {
  const trees = new Map<string, Merge[]>()
  return (rows, k) => {
    const id = `${rows.length}:${rows.map((r) => r.join(',')).join(';')}`
    let merges = trees.get(id)
    if (merges === undefined) {
      merges = agglomerate(rows, linkage)
      if (trees.size >= limit) trees.delete(trees.keys().next().value as string)
      trees.set(id, merges)
    }
    return cutK(rows.length, merges, Math.min(k, rows.length))
  }
}

/** Gap(k) = mean over B uniform reference sets of log W*ₖ − log Wₖ, with s = sd · √(1 + 1/B) (engine `gapStatistic`). */
export function gap(x: Rows, k: number, cluster: Clusterer, key: Key, B: number): { gap: number; s: number } {
  const r = gapStatistic(x, [k], key, { references: B, cluster })
  return { gap: r.gap[0] ?? NaN, s: r.se[0] ?? NaN }
}

/** The gap statistic's rule over k = 1 … kMax + 1: the smallest k with Gap(k) ≥ Gap(k + 1) − s(k + 1), else kMax. */
export function gapChoice(x: Rows, kMax: number, cluster: Clusterer, key: Key, B: number): number {
  const ks = Array.from({ length: kMax + 1 }, (_, i) => i + 1)
  const r = gapStatistic(x, ks, key, { references: B, cluster })
  const i = ks.findIndex((_, j) => j < kMax && (r.gap[j] ?? 0) >= (r.gap[j + 1] ?? 0) - (r.se[j + 1] ?? 0))
  return i < 0 ? kMax : i + 1
}

/**
 * Cluster-wise stability (Hennig 2007, engine `clusterwiseStability` on subsamples of a fraction `frac` of the rows):
 * the best Jaccard similarity of each cluster of the full-data cut with a cluster of the subsample's own cut, averaged
 * over clusters and subsamples, in [0, 1].
 */
export function stability(x: Rows, k: number, cluster: Clusterer, key: Key, B: number, frac: number): number {
  const r = clusterwiseStability(x, (rows, kk) => cluster(rows, k, kk), {
    key,
    reps: B,
    scheme: 'subsample',
    fraction: frac,
  })
  const used = r.used.reduce((a, b) => a + b, 0)
  return used > 0 ? r.jaccard.reduce((a, j, c) => a + j * (r.used[c] ?? 0), 0) / used : NaN
}
