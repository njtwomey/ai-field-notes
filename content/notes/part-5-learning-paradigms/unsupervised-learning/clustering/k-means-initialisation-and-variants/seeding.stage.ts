/**
 * The seeding study: eight Gaussian blobs, and k-means with k = 8 started 100 times from each of three seedings:
 * k distinct random points, k-means++ with one candidate per pick (Arthur and Vassilvitskii), and the greedy
 * k-means++ that scikit-learn and omai use by default (2 + ln k candidates per pick, the best kept). Every run is
 * omai's Lloyd algorithm to convergence.
 */
import { initialCentres, kMeans, kmeansPlusPlus } from 'omai-engine/cluster'
import { makeBlobs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

export const K = 8
export const RESTARTS = 100
export type Seeding = 'random' | 'kmeans++' | 'greedy'
export const SEEDINGS: readonly Seeding[] = ['random', 'kmeans++', 'greedy']

/** n points in eight blobs (standard deviation 0.6) with centres drawn uniformly in [-6, 6]², from one fixed key. */
export function eightBlobs(n: number): number[][] {
  const { data } = makeBlobs(keyFromPath(0, 1), { n, centers: K, sd: 0.6, boxSize: 6 })
  return toArray(data.x) as number[][]
}

/** The starting centres of restart `seed` under a seeding. */
export function seeds(x: number[][], seeding: Seeding, seed: number): number[][] {
  const key = keyFromPath(0, seed)
  if (seeding === 'random') return initialCentres(x, K, 'random', key)
  return kmeansPlusPlus(x, K, seeding === 'greedy' ? { key } : { key, nLocalTrials: 1 }).centres
}

export type SeedingInput = { n: number }
export type SeedingResult = { inertia: Record<Seeding, number[]>; best: number }

/** Final inertia of every restart under every seeding, and the lowest inertia found. */
export function restarts({ n }: SeedingInput, progress: (f: number) => void = () => {}): SeedingResult {
  const x = eightBlobs(n)
  const inertia: Record<Seeding, number[]> = { random: [], 'kmeans++': [], greedy: [] }
  for (let s = 0; s < RESTARTS; s++) {
    for (const seeding of SEEDINGS) {
      const fit = kMeans.with({ nClusters: K, init: seeds(x, seeding, s), maxIter: 100 }).fit({ x })
      inertia[seeding].push(fit.params.inertia)
    }
    if (s % 10 === 9) progress((s + 1) / RESTARTS)
  }
  const best = Math.min(...SEEDINGS.flatMap((g) => inertia[g]))
  return { inertia, best }
}
