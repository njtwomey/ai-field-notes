/**
 * Figure code for subspace clustering and co-clustering, composed from omai-engine calls.
 *
 * Sparse subspace clustering (Elhamifar and Vidal) is not in the engine; `sparseSubspaceClustering` stands in for it:
 * one lasso per point over the other points (`lassoCoordinateDescent`), the symmetric affinity |C| + |C|ᵀ, and spectral
 * clustering of that affinity (`spectralClusteringEmbedding` with a precomputed affinity, then `kMeans`). Co-clustering
 * uses the engine's `makeBiclusters`, `spectralCoclustering` and `consensusScore` as they are.
 */
import { consensusScore, kMeans, spectralClusteringEmbedding, spectralCoclustering } from 'omai-engine/cluster'
import { makeBiclusters } from 'omai-engine/datasets'
import { adjustedRandScore } from 'omai-engine/metrics'
import { lassoCoordinateDescent } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** The directions of the three lines through the origin (normalised in `linesData`). */
const DIRECTIONS = [
  [1, 0, 0.3],
  [0.5, 0.87, -0.4],
  [-0.5, 0.87, 0.6],
]

/**
 * Points on three lines through the origin of 3-D space: `perLine` points on each at signed distances 0.3 to 1.5 from
 * the origin, plus isotropic Gaussian noise of standard deviation `noise`.
 */
export function linesData(perLine: number, noise: number, seed: number): { x: number[][]; y: number[] } {
  const gen = new Generator(keyFromPath(0, 11, seed))
  const n = 3 * perLine
  const mag = toFlat(gen.uniform([n], 0.3, 1.5))
  const sign = toFlat(gen.integers(0, 2, [n]))
  const eps = toFlat(gen.normal([n, 3], 0, noise))
  const x: number[][] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const line = Math.floor(i / perLine)
    const d = DIRECTIONS[line]
    const norm = Math.hypot(d[0], d[1], d[2])
    const t = (sign[i] ? 1 : -1) * mag[i]
    x.push([0, 1, 2].map((a) => (t * d[a]) / norm + eps[3 * i + a]))
    y.push(line)
  }
  return { x, y }
}

/** The result of sparse subspace clustering: labels, the coefficient matrix, the affinity and two diagnostics. */
export interface SscResult {
  readonly labels: number[]
  /** `coef[i][j]`: the weight of point j in the sparse code of point i (0 on the diagonal). */
  readonly coef: number[][]
  /** The symmetric affinity |C| + |C|ᵀ. */
  readonly affinity: number[][]
  /** Mean number of nonzero coefficients per point. */
  readonly nonzeros: number
  /** The share of the coefficients' absolute mass that falls on points of the same true subspace. */
  readonly preserving: number
  /** Points whose code is all zeros: they have no edge of their own in the affinity. */
  readonly empty: number
}

/**
 * Stand-in for an engine `sparseSubspaceClustering`: each point is written as a sparse combination of the others by
 * the lasso min ½‖xᵢ − X₋ᵢ c‖² + λ‖c‖₁, and the affinity |C| + |C|ᵀ is cut into k groups by spectral clustering.
 */
export function sparseSubspaceClustering(
  x: number[][],
  k: number,
  lambda: number,
  truth?: readonly number[],
): SscResult {
  const n = x.length
  const d = x[0].length
  const coef = Array.from({ length: n }, () => new Array<number>(n).fill(0))
  let nnz = 0
  let empty = 0
  let same = 0
  let total = 0
  for (let i = 0; i < n; i++) {
    const others = x.filter((_, j) => j !== i)
    // The dictionary is [d, n − 1]: one column per other point.
    const dict = Array.from({ length: d }, (_, a) => others.map((p) => p[a]))
    const c = toFlat(lassoCoordinateDescent(dict, x[i], lambda).coef)
    if (c.every((v) => Math.abs(v) <= 1e-8)) empty++
    for (let m = 0; m < n - 1; m++) {
      const j = m < i ? m : m + 1
      const v = c[m]
      coef[i][j] = v
      if (Math.abs(v) > 1e-8) nnz++
      total += Math.abs(v)
      if (truth && truth[i] === truth[j]) same += Math.abs(v)
    }
  }
  const affinity = coef.map((row, i) => row.map((v, j) => Math.abs(v) + Math.abs(coef[j][i])))
  const { data } = spectralClusteringEmbedding(affinity, { nClusters: k, affinity: 'precomputed' })
  const embedding = Array.from({ length: n }, (_, i) => data.slice(i * k, (i + 1) * k))
  const labels = kMeans
    .with({ nClusters: k, nInit: 10 })
    .fit({ x: embedding }, { key: keyFromPath(0, 12), explain: false }).params.labels
  return { labels, coef, affinity, nonzeros: nnz / n, preserving: total > 0 ? same / total : 0, empty }
}

/** k-means on the raw coordinates, for comparison. */
export function rawKMeans(x: number[][], k: number): number[] {
  return kMeans.with({ nClusters: k, nInit: 10 }).fit({ x }, { key: keyFromPath(0, 13), explain: false }).params.labels
}

export const ari = (y: readonly number[], labels: readonly number[]) =>
  adjustedRandScore([...y], [...labels]).estimate.value

/** A block-diagonal matrix with four planted biclusters, shuffled, and spectral co-clustering's recovery of it. */
export interface CoclusterRun {
  /** The matrix as observed (rows and columns shuffled). */
  readonly x: number[][]
  /** The same matrix with rows and columns sorted by the found co-clusters. */
  readonly sorted: number[][]
  readonly rowOrder: number[]
  readonly columnOrder: number[]
  /** The consensus score of the found biclusters against the planted ones (1 = identical). */
  readonly score: number
}

export function coclusterRun(noise: number, seed: number, k = 4): CoclusterRun {
  const truth = makeBiclusters(keyFromPath(0, 31, seed), [48, 36], k, { noise, minval: 2, maxval: 4, shuffle: true })
  // Spectral co-clustering needs a non-negative matrix: clip the noise below zero.
  const x = (toArray(truth.x) as number[][]).map((row) => row.map((v) => Math.max(0, v)))
  const fit = spectralCoclustering.with({ nClusters: k, init: 'k-means++' }).fit({ x })
  const { rowLabels, columnLabels } = fit.params
  const order = (labels: readonly number[]) =>
    labels
      .map((l, i) => [l, i] as const)
      .sort((a, b) => a[0] - b[0] || a[1] - b[1])
      .map(([, i]) => i)
  const rowOrder = order(rowLabels)
  const columnOrder = order(columnLabels)
  const sorted = rowOrder.map((i) => columnOrder.map((j) => x[i][j]))
  const score = consensusScore(fit.params, { rows: truth.rows, columns: truth.columns })
  return { x, sorted, rowOrder, columnOrder, score }
}
