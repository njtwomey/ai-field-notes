/**
 * The study behind the high-dimensional clustering figure, composed from omai-engine calls: two Gaussian clusters
 * separated along one coordinate, padded with pure-noise coordinates (`Generator.normal`), clustered by k-means on all
 * coordinates and by k-means after projecting onto two principal components (`pca`, `kMeans`), each scored by the
 * adjusted Rand index (`adjustedRandScore`) against the generating clusters.
 */
import { kMeans } from 'omai-engine/cluster'
import { pca } from 'omai-engine/decomposition'
import { adjustedRandScore } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** Noise coordinates added to the two base coordinates; the dimension is D = p + 2. */
export const NOISE_DIMS = [0, 2, 5, 10, 20, 50, 100, 200, 400, 1000]

export interface HighDimInput {
  /** Separation of the two cluster centres along the first coordinate, in units of the noise sd. */
  readonly delta: number
  /** Points per cluster. */
  readonly perCluster: number
  /** Data sets averaged per dimension. */
  readonly repeats: number
}

export interface HighDimResult {
  readonly dims: number[]
  /** Mean ARI of k-means on all D coordinates, per dimension. */
  readonly ariRaw: number[]
  /** Mean ARI of k-means on the first two principal components, per dimension. */
  readonly ariPca: number[]
  /** Measured mean squared distance between clusters over that within clusters, per dimension. */
  readonly ratio: number[]
  /** For the first data set at each dimension: the first two principal component scores and the two labellings. */
  readonly views: { pcs: [number, number][]; truth: number[]; raw: number[] }[]
}

/** Two clusters of `perCluster` points in D = p + 2 dimensions, centres ±delta/2 on the first coordinate, sd 1. */
export function twoClusters(p: number, delta: number, perCluster: number, seed: number) {
  const n = 2 * perCluster
  const d = p + 2
  const z = toFlat(new Generator(keyFromPath(0, 41, p, seed)).normal([n, d]))
  const x = Array.from({ length: n }, (_, i) => {
    const row = Array.from(z.slice(i * d, (i + 1) * d))
    row[0] += i < perCluster ? -delta / 2 : delta / 2
    return row
  })
  const y = Array.from({ length: n }, (_, i) => (i < perCluster ? 0 : 1))
  return { x, y }
}

function meanSquaredRatio(x: number[][], y: number[]): number {
  let within = 0
  let nw = 0
  let between = 0
  let nb = 0
  for (let i = 0; i < x.length; i++)
    for (let j = i + 1; j < x.length; j++) {
      let s = 0
      for (let a = 0; a < x[i].length; a++) s += (x[i][a] - x[j][a]) ** 2
      if (y[i] === y[j]) {
        within += s
        nw++
      } else {
        between += s
        nb++
      }
    }
  return between / nb / (within / nw)
}

export function highDimStudy(input: HighDimInput, progress: (fraction: number) => void): HighDimResult {
  const { delta, perCluster, repeats } = input
  const ariRaw: number[] = []
  const ariPca: number[] = []
  const ratio: number[] = []
  const views: HighDimResult['views'] = []
  const total = NOISE_DIMS.length * repeats
  let done = 0
  for (const p of NOISE_DIMS) {
    let a = 0
    let b = 0
    let r = 0
    for (let s = 0; s < repeats; s++) {
      const { x, y } = twoClusters(p, delta, perCluster, s)
      const key = keyFromPath(0, 42, p, s)
      const raw = kMeans.with({ nClusters: 2, nInit: 3 }).fit({ x }, { key, explain: false }).params.labels
      const fit = pca.with({ nComponents: 2, solver: 'full' }).fit({ x })
      const pcs = toArray(fit.transform(x)) as [number, number][]
      const proj = kMeans.with({ nClusters: 2, nInit: 3 }).fit({ x: pcs }, { key, explain: false }).params.labels
      a += adjustedRandScore(y, raw).estimate.value
      b += adjustedRandScore(y, proj).estimate.value
      r += meanSquaredRatio(x, y)
      if (s === 0) views.push({ pcs, truth: y, raw })
      progress(++done / total)
    }
    ariRaw.push(a / repeats)
    ariPca.push(b / repeats)
    ratio.push(r / repeats)
  }
  return { dims: NOISE_DIMS.map((p) => p + 2), ariRaw, ariPca, ratio, views }
}
