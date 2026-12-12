/**
 * The comparison: eight clustering methods from omai on five standardised two-dimensional datasets, each scored by
 * the adjusted Rand index against the generating labels. The methods that need a number of clusters are given the
 * true one; the density methods get fixed settings that suit standardised data.
 */
import {
  agglomerativeClustering,
  dbscan,
  estimateBandwidth,
  hdbscanClustering,
  kMeans,
  meanShift,
  spectralClustering,
} from 'omai-engine/cluster'
import { generate } from 'omai-engine/data'
import { anisotropicBlobs, blobs, moons, rings, unequalVarianceBlobs } from 'omai-engine/datasets'
import { adjustedRandScore } from 'omai-engine/metrics'
import { gaussianMixture } from 'omai-engine/mixture'
import { keyFromPath } from 'omai-engine/random'
import { standardise } from 'omai-engine/stats'
import { toArray, toFlat } from 'omai-engine/tensor'

export const DATASETS = [
  { id: 'blobs', label: 'round blobs' },
  { id: 'anisotropic', label: 'sheared blobs' },
  { id: 'unequal', label: 'unequal spreads' },
  { id: 'moons', label: 'two moons' },
  { id: 'rings', label: 'two rings' },
] as const
export type DatasetId = (typeof DATASETS)[number]['id']

export const METHODS = [
  { id: 'kmeans', label: 'k-means' },
  { id: 'gmm', label: 'Gaussian mixture' },
  { id: 'ward', label: 'Ward linkage' },
  { id: 'single', label: 'single linkage' },
  { id: 'dbscan', label: 'DBSCAN' },
  { id: 'hdbscan', label: 'HDBSCAN' },
  { id: 'meanshift', label: 'mean shift' },
  { id: 'spectral', label: 'spectral' },
] as const
export type MethodId = (typeof METHODS)[number]['id']

/** The fixed data seed of each dataset (the sheared and unequal-spread layouts depend on it). */
const DATA_SEED: Record<DatasetId, number> = { blobs: 7, anisotropic: 47, unequal: 42, moons: 7, rings: 7 }

/** n standardised points and their generating labels. */
export function dataset(id: DatasetId, n: number): { x: number[][]; y: number[]; k: number } {
  const key = keyFromPath(0, DATA_SEED[id])
  const d =
    id === 'blobs'
      ? generate(blobs, { knobs: { n, centers: 3, clusterStd: 1 }, key }).data
      : id === 'anisotropic'
        ? generate(anisotropicBlobs, { knobs: { n }, key }).data
        : id === 'unequal'
          ? generate(unequalVarianceBlobs, { knobs: { n }, key }).data
          : id === 'moons'
            ? generate(moons, { knobs: { n, noise: 0.06, spacing: 'random' }, key }).data
            : generate(rings, { knobs: { n, noise: 0.1 }, key }).data
  const x = toArray(standardise(d.x).transformed) as number[][]
  return { x, y: Array.from(toFlat(d.y), Number), k: d.classes.length }
}

/** One method's labels (below 0 is noise) on standardised points, given the true number of clusters k. */
export function cluster(method: MethodId, x: number[][], k: number): number[] {
  const key = keyFromPath(0, 1)
  switch (method) {
    case 'kmeans':
      return kMeans.with({ nClusters: k, nInit: 3 }).fit({ x }, { key }).params.labels
    case 'gmm':
      return Array.from(
        toFlat(gaussianMixture.with({ nComponents: k, nInit: 5 }).fit({ x }, { key }).predict(x)),
        Number,
      )
    case 'ward':
      return agglomerativeClustering.with({ nClusters: k, linkage: 'ward' }).fit({ x }).params.labels
    case 'single':
      return agglomerativeClustering.with({ nClusters: k, linkage: 'single' }).fit({ x }).params.labels
    case 'dbscan':
      return dbscan.with({ eps: 0.3, minSamples: 5 }).fit({ x }).params.labels
    case 'hdbscan':
      return hdbscanClustering({ minClusterSize: 15 }).fit({ x }).params.labels
    case 'meanshift':
      return meanShift.with({ bandwidth: estimateBandwidth(x, 0.2) }).fit({ x }).params.labels
    case 'spectral':
      return spectralClustering
        .with({ nClusters: k, affinity: 'nearest_neighbors', nNeighbors: 10, nInit: 3 })
        .fit({ x }, { key }).params.labels
  }
}

export type CompareInput = { n: number }
export type Run = { labels: number[]; ari: number; clusters: number; noise: number; ms: number }
export type DatasetResult = { x: number[][]; y: number[]; runs: Record<MethodId, Run> }
export type CompareResult = Record<DatasetId, DatasetResult>

/** Every method on every dataset. */
export function compare({ n }: CompareInput, progress: (f: number) => void = () => {}): CompareResult {
  const out = {} as CompareResult
  DATASETS.forEach(({ id }, di) => {
    const { x, y, k } = dataset(id, n)
    const runs = {} as Record<MethodId, Run>
    for (const { id: m } of METHODS) {
      const t0 = performance.now()
      const labels = cluster(m, x, k)
      const ms = performance.now() - t0
      runs[m] = {
        labels,
        ari: adjustedRandScore(y, labels).estimate.value,
        clusters: new Set(labels.filter((l) => l >= 0)).size,
        noise: labels.filter((l) => l < 0).length,
        ms,
      }
    }
    out[id] = { x, y, runs }
    progress((di + 1) / DATASETS.length)
  })
  return out
}
