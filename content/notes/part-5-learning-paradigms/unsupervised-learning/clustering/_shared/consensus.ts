/**
 * Figure code for consensus clustering, composed from omai-engine calls. Consensus clustering is not in the engine;
 * `coAssociation` stands in for it: k-means (`kMeans`) on random subsamples (`choice`), the share of runs that put
 * each sampled pair together, a consensus partition by average linkage on 1 − M (`linkageMatrix` with a
 * precomputed metric, then `cutTree`), and the proportion of ambiguous pairs used to choose the number of clusters.
 */
import { cutTree, kMeans, linkageMatrix } from 'omai-engine/cluster'
import { makeBlobs } from 'omai-engine/datasets'
import { adjustedRandScore } from 'omai-engine/metrics'
import { choice, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** Four blobs of 30 points (sd 0.8): two well apart, two close together. */
export function consensusData(seed: number): { x: number[][]; y: number[] } {
  const { data } = makeBlobs(keyFromPath(0, 21, seed), {
    centers: [
      [0, 0],
      [6, 0],
      [3, 5],
      [4.6, 6.2],
    ],
    sd: 0.8,
    counts: [30, 30, 30, 30],
  })
  return { x: toArray(data.x) as number[][], y: Array.from(toFlat(data.y), Number) }
}

/**
 * Stand-in for an engine `coAssociation`: run k-means with k clusters on `runs` random subsamples holding a
 * `fraction` of the points, and return M with M[i][j] = (runs that put i and j together) / (runs that sampled both).
 * Pairs never sampled together get 0.
 */
export function coAssociation(x: number[][], k: number, runs: number, fraction: number, seed: number): number[][] {
  const n = x.length
  const m = Math.max(k, Math.round(fraction * n))
  const together = Array.from({ length: n }, () => new Float64Array(n))
  const sampled = Array.from({ length: n }, () => new Float64Array(n))
  for (let h = 0; h < runs; h++) {
    const idx = Array.from(toFlat(choice(keyFromPath(seed, 7, k, h), n, m, { replace: false })), Number)
    const labels = kMeans
      .with({ nClusters: k, nInit: 1 })
      .fit({ x: idx.map((i) => x[i]) }, { key: keyFromPath(seed + 1, 7, k, h), explain: false }).params.labels
    for (let a = 0; a < m; a++)
      for (let b = 0; b < m; b++) {
        sampled[idx[a]][idx[b]] += 1
        if (labels[a] === labels[b]) together[idx[a]][idx[b]] += 1
      }
  }
  return together.map((row, i) => Array.from(row, (v, j) => (sampled[i][j] > 0 ? v / sampled[i][j] : 0)))
}

/** The consensus partition: average linkage on the dissimilarity 1 − M, cut at k clusters. */
export function consensusPartition(mat: number[][], k: number): number[] {
  const dist = mat.map((row, i) => row.map((v, j) => (i === j ? 0 : 1 - v)))
  return cutTree(linkageMatrix(dist, 'average', 'precomputed'), mat.length, { nClusters: k })
}

/** The proportion of ambiguous pairs: off-diagonal entries of M strictly between `lo` and `hi`. */
export function ambiguity(mat: number[][], lo = 0.1, hi = 0.9): number {
  let count = 0
  let total = 0
  for (let i = 0; i < mat.length; i++)
    for (let j = i + 1; j < mat.length; j++) {
      total++
      if (mat[i][j] > lo && mat[i][j] < hi) count++
    }
  return count / total
}

export interface ConsensusAtK {
  readonly k: number
  readonly mat: number[][]
  readonly labels: number[]
  readonly ambiguous: number
  readonly ari: number
}

/** Consensus clustering at every k of a range, on one data set. */
export function consensusSweep(
  x: number[][],
  y: number[],
  ks: readonly number[],
  runs: number,
  fraction: number,
  seed: number,
): ConsensusAtK[] {
  return ks.map((k) => {
    const mat = coAssociation(x, k, runs, fraction, seed)
    const labels = consensusPartition(mat, k)
    return { k, mat, labels, ambiguous: ambiguity(mat), ari: adjustedRandScore(y, labels).estimate.value }
  })
}

/** The rows of M reordered so that points of one consensus cluster are adjacent. */
export function sortedByLabels(mat: number[][], labels: readonly number[]): number[][] {
  const order = labels
    .map((l, i) => [l, i] as const)
    .sort((a, b) => a[0] - b[0] || a[1] - b[1])
    .map(([, i]) => i)
  return order.map((i) => order.map((j) => mat[i][j]))
}
