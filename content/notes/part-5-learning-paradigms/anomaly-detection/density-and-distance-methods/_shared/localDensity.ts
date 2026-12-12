import { knnDetector, localOutlierFactor, type FittedKnnDetector, type FittedLof } from 'omai-engine/anomaly'
import { makeBlobs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export type Pt = [number, number]
export type Score = 'knn' | 'knnMean' | 'lof'

export type DensityModel = {
  points: Pt[]
  k: number
  /** Training scores, each point left out of its own neighbourhood. */
  train: Record<Score, number[]>
  score: (q: Pt[]) => Record<Score, number[]>
}

/**
 * The three neighbour scores of omai-engine on one data set: the distance to the k-th neighbour and the mean distance
 * to the k neighbours (knnDetector), and the local outlier factor (localOutlierFactor). New points are scored against
 * the fitted set (novelty mode).
 */
export function fitDensity(points: Pt[], k: number): DensityModel {
  const largest: FittedKnnDetector = knnDetector({ nNeighbors: k }).fit({ x: points })
  const mean: FittedKnnDetector = knnDetector({ nNeighbors: k, aggregation: 'mean' }).fit({ x: points })
  const lof: FittedLof = localOutlierFactor({ nNeighbors: k }).fit({ x: points })
  return {
    points,
    k,
    train: { knn: [...largest.params.scores], knnMean: [...mean.params.scores], lof: [...lof.params.scores] },
    score: (q) => ({
      knn: Array.from(toFlat(largest.scoreSamples(q))),
      knnMean: Array.from(toFlat(mean.scoreSamples(q))),
      lof: Array.from(toFlat(lof.scoreSamples(q))),
    }),
  }
}

/** The planted points: two just outside the tight cluster (local outliers) and one far from both (a global outlier). */
export const PLANTED: Pt[] = [
  [1.5, -0.9],
  [-1.3, 1.2],
  [8.5, -2],
]

/**
 * A tight cluster (80 points, spread 0.35, at the origin) and a diffuse cluster (60 points, spread 1.4, at (5, 3)) from
 * omai's makeBlobs, then the three planted outliers.
 */
export function twoDensityData(seed = 0): { points: Pt[]; planted: number[] } {
  const { data } = makeBlobs(keyFromPath(seed, 0), {
    centers: [
      [0, 0],
      [5, 3],
    ],
    counts: [80, 60],
    sd: [0.35, 1.4],
    shuffle: false,
  })
  const flat = toFlat(data.x)
  const points = Array.from({ length: flat.length / 2 }, (_, i): Pt => [flat[2 * i], flat[2 * i + 1]])
  return { points: [...points, ...PLANTED], planted: PLANTED.map((_, j) => points.length + j) }
}
