import { kMeans } from 'omai-engine/cluster'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
/** Small 2-D helpers shared by the approximate nearest-neighbour widgets; the k-means fits are omai-engine's `kMeans`. */

export type P = [number, number]

export const dist2 = (a: P, b: P) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

/** Index of the point in `pts` nearest to `q`. */
export function nearest(pts: P[], q: P): number {
  let best = 0
  let bestD = Infinity
  pts.forEach((p, i) => {
    const d = dist2(p, q)
    if (d < bestD) {
      bestD = d
      best = i
    }
  })
  return best
}

/** Indices of `pts` sorted by distance to `q`. */
export function rankBy(pts: P[], q: P): number[] {
  return pts
    .map((p, i) => [dist2(p, q), i] as const)
    .sort((a, b) => a[0] - b[0])
    .map(([, i]) => i)
}

/** `n` points from a mixture of `clusters` round Gaussian blobs with centres uniform in [-3, 3]². */
export function blobs(n: number, clusters: number, spread: number, seed: number): P[] {
  const g = new Generator(keyFromPath(0, seed))
  const centres = Array.from({ length: clusters }, (): P => [6 * item(g.uniform([])) - 3, 6 * item(g.uniform([])) - 3])
  return Array.from({ length: n }, (): P => {
    const c = centres[Math.floor(item(g.uniform([])) * clusters)]
    return [c[0] + spread * item(g.normal([])), c[1] + spread * item(g.normal([]))]
  })
}

/** k-means in 2-D (omai-engine `kMeans`, k-means++ seeding from the seed's key); returns centres and assignments. */
export function kmeans2d(pts: P[], k: number, seed: number, iters = 25): { centres: P[]; assign: number[] } {
  const fit = kMeans.with({ nClusters: k, maxIter: iters }).fit({ x: pts }, { key: keyFromPath(0, seed) })
  return { centres: fit.params.centres.map((c): P => [c[0], c[1]]), assign: [...fit.params.labels] }
}

/**
 * k-means on scalars (a 1-D codebook of size k) by omai-engine's `kMeans`, started at evenly spaced quantiles.
 * Returns sorted centres.
 */
export function kmeans1d(values: number[], k: number, iters = 40): number[] {
  const sorted = [...values].sort((a, b) => a - b)
  const init = Array.from({ length: k }, (_, j) => [sorted[Math.floor(((j + 0.5) / k) * sorted.length)]])
  const fit = kMeans.with({ nClusters: k, init, maxIter: iters }).fit({ x: values.map((v) => [v]) })
  return fit.params.centres.map((c) => c[0]).sort((a, b) => a - b)
}

export function nearest1d(centres: number[], v: number): number {
  let best = 0
  for (let j = 1; j < centres.length; j++) if (Math.abs(centres[j] - v) < Math.abs(centres[best] - v)) best = j
  return best
}
