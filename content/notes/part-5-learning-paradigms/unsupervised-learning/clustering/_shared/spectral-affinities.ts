/**
 * Figure code for spectral clustering: Ng–Jordan–Weiss spectral clustering with a global Gaussian affinity
 * (`affinityMatrix`, the embedding `spectralClusteringEmbedding`, `kMeans` on it) and the eigenvalues of the
 * normalised Laplacian (`normalisedLaplacian`, `eigvalsh`). The self-tuning affinity of Zelnik-Manor and Perona is
 * not in omai-engine: `selfTuningAffinity` stands in for it, composed from `cdist` and `kNearest`, and is
 * clustered through the precomputed-affinity embedding and `kMeans`. Three blobs at two scales (`makeBlobs`) and the adjusted Rand index
 * (`adjustedRandScore`) make the study of the figure.
 */
import { affinityMatrix, kMeans, spectralClusteringEmbedding } from 'omai-engine/cluster'
import { makeBlobs } from 'omai-engine/datasets'
import { normalisedLaplacian } from 'omai-engine/graph'
import { adjustedRandScore } from 'omai-engine/metrics'
import { cdist } from 'omai-engine/numerics/geometry'
import { eigvalsh } from 'omai-engine/numerics/linalg'
import { kNearest } from 'omai-engine/numerics/spatial'
import { type Key, keyFromPath } from 'omai-engine/random'
import { fromStorage, toArray, toFlat } from 'omai-engine/tensor'
import type { Vec2 } from './centres'

/** Lloyd's algorithm from k-means++ starts (omai's kMeans, `seeds` restarts). */
export function kmeans(points: Vec2[], k: number, seeds = 5, key: Key = keyFromPath(0, 0)): number[] {
  return kMeans.with({ nClusters: k, nInit: seeds }).fit({ x: points }, { key, explain: false }).params.labels
}

/**
 * Ng–Jordan–Weiss spectral clustering into k clusters with a Gaussian similarity of width `lengthscale`
 * (exp(−|x − y|² / 2ℓ²), zero diagonal), 10 k-means restarts on the embedding: the labels, the row-normalised
 * spectral embedding, the k largest eigenvalues of the normalised affinity D^(−1/2) W D^(−1/2) (one minus the smallest
 * of the normalised Laplacian).
 */
export function spectralFit(points: Vec2[], lengthscale: number, k = 2, key: Key = keyFromPath(0, 0)) {
  const n = points.length
  const gamma = 1 / (2 * lengthscale * lengthscale)
  const w = affinityMatrix(points, 'rbf', { gamma })
  for (let i = 0; i < n; i++) w[i * n + i] = 0
  const affinity = fromStorage(Float64Array.from(w), [n, n], 'float64')
  const laplacianEigenvalues = Array.from(toFlat(eigvalsh(normalisedLaplacian(affinity)))).slice(0, k)
  // The spectralClustering estimator caps gamma at 100 (ℓ ≥ 0.071), so the embedding and its k-means run separately.
  const { data } = spectralClusteringEmbedding(points, { nClusters: k, affinity: 'rbf', gamma })
  const embedding = Array.from({ length: n }, (_, i) => data.slice(i * k, (i + 1) * k))
  const labels = kMeans.with({ nClusters: k, nInit: 10 }).fit({ x: embedding }, { key, explain: false }).params.labels
  return {
    embedding,
    labels,
    eigenvalues: laplacianEigenvalues.map((e) => 1 - e),
    laplacianEigenvalues,
  }
}

/** The distance from each point to its K-th nearest other point: the local scale σᵢ of self-tuning. */
export function localScales(x: readonly (readonly number[])[], neighbours: number): number[] {
  const k = Math.min(neighbours, x.length - 1)
  return (toArray(kNearest(x as number[][], undefined, k, { excludeSelf: true }).distances) as number[][]).map(
    (r) => r[k - 1],
  )
}

/** The distance from a location to its K-th nearest data point: the scale a point placed there would get. */
export function scaleAt(x: readonly (readonly number[])[], at: readonly number[], neighbours: number): number {
  const k = Math.min(neighbours, x.length)
  const row = (toArray(kNearest(x as number[][], [at as number[]], k).distances) as number[][])[0]
  return row[k - 1]
}

/**
 * Stand-in for an engine self-tuning affinity (Zelnik-Manor and Perona 2004): W_ij = exp(−d²(xᵢ, xⱼ) / (σᵢ σⱼ)) with
 * σᵢ the distance from xᵢ to its K-th nearest neighbour, zero diagonal; flat `[n, n]`.
 */
export function selfTuningAffinity(x: readonly (readonly number[])[], neighbours: number): number[] {
  const n = x.length
  const sigma = localScales(x, neighbours)
  const d = toFlat(cdist(x as number[][], x as number[][]))
  const w = new Array<number>(n * n)
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) w[i * n + j] = i === j ? 0 : Math.exp(-(d[i * n + j] ** 2) / (sigma[i] * sigma[j]))
  return w
}

/** The global Gaussian affinity exp(−|x − y|² / 2ℓ²) with zero diagonal, flat `[n, n]`. */
export function globalAffinity(x: readonly (readonly number[])[], lengthscale: number): number[] {
  const n = x.length
  const w = affinityMatrix(x as number[][], 'rbf', { gamma: 1 / (2 * lengthscale * lengthscale) })
  for (let i = 0; i < n; i++) w[i * n + i] = 0
  return w
}

/** Ng–Jordan–Weiss on a given affinity (flat `[n, n]`): the row-normalised embedding, then k-means with 10 restarts. */
export function clusterAffinity(w: readonly number[], n: number, k: number, key: Key = keyFromPath(3, 1)): number[] {
  const rows = Array.from({ length: n }, (_, i) => w.slice(i * n, (i + 1) * n))
  const { data } = spectralClusteringEmbedding(rows, { nClusters: k, affinity: 'precomputed' })
  const embedding = Array.from({ length: n }, (_, i) => data.slice(i * k, (i + 1) * k))
  return kMeans.with({ nClusters: k, nInit: 10 }).fit({ x: embedding }, { key, explain: false }).params.labels
}

/** Agreement of a labelling with the generating blobs. */
export const ari = (truth: readonly number[], labels: readonly number[]) =>
  adjustedRandScore(truth as number[], labels as number[]).estimate.value

/** Three clusters at two scales: two tight blobs (sd 0.08) 0.6 apart and a wide one (sd 1) about 3 away. */
export function twoScales(seed = 0): { x: Vec2[]; y: number[] } {
  const g = makeBlobs(keyFromPath(5, seed), {
    centers: [
      [0, 0],
      [0.6, 0],
      [3.5, 0.5],
    ],
    counts: [50, 50, 150],
    sd: [0.08, 0.08, 1],
    shuffle: false,
  })
  return {
    x: (toArray(g.data.x) as number[][]).map((r): Vec2 => [r[0], r[1]]),
    y: Array.from(toFlat(g.data.y), Number),
  }
}

/** The global lengthscales of the sweep: 20 values evenly spaced in log from 0.03 to 2. */
export const LENGTHSCALES = Array.from({ length: 20 }, (_, i) => 0.03 * (2 / 0.03) ** (i / 19))

export interface ScaleSweep {
  readonly lengthscales: number[]
  /** The labels with the global affinity at each lengthscale. */
  readonly labels: number[][]
  /** Their adjusted Rand index against the blobs. */
  readonly ari: number[]
}

/** Spectral clustering with the global affinity at every lengthscale of {@link LENGTHSCALES}, on {@link twoScales}. */
export function globalScaleSweep(progress: (fraction: number) => void = () => {}): ScaleSweep {
  const { x, y } = twoScales()
  const labels: number[][] = []
  const scores: number[] = []
  LENGTHSCALES.forEach((l, i) => {
    const lab = clusterAffinity(globalAffinity(x, l), x.length, 3)
    labels.push(lab)
    scores.push(ari(y, lab))
    progress((i + 1) / LENGTHSCALES.length)
  })
  return { lengthscales: LENGTHSCALES.slice(), labels, ari: scores }
}
