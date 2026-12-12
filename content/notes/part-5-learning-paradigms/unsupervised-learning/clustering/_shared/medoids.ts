/**
 * Figure code for k-medoids, composed from omai-engine calls: PAM run step by step (`pamAlgorithm` through
 * `iterate`), k-medoids and k-means fits beside each other on data with one movable outlier.
 */
import { kMeans, kMedoids, pamAlgorithm, type MedoidState } from 'omai-engine/cluster'
import { makeBlobs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export type Vec2 = [number, number]
export type Dissimilarity = 'manhattan' | 'euclidean'

export const DISSIMILARITY_OPTIONS = [
  { value: 'manhattan', label: 'Manhattan (L1)' },
  { value: 'euclidean', label: 'Euclidean (L2)' },
] as const satisfies readonly { value: Dissimilarity; label: string }[]

/** The seven points of the worked example, named a to g: two groups of three and an outlier g above the second. */
export const WORKED: Vec2[] = [
  [1, 0],
  [2, 3],
  [1, 1],
  [9, 2],
  [10, 2],
  [8, 2],
  [9, 11],
]
export const WORKED_NAMES = ['a', 'b', 'c', 'd', 'e', 'f', 'g']

/** Every state of PAM from the first BUILD step to convergence: medoid rows, labels and total dissimilarity. */
export function pamTrace(points: Vec2[], k: number, metric: Dissimilarity): MedoidState[] {
  const states: MedoidState[] = []
  for (const { state } of iterate(pamAlgorithm(points, { nClusters: k, metric }), { maxSteps: 50 })) states.push(state)
  return states
}

/** Two round blobs of 20 points each, the second centred at (6, 0). */
export function twoBlobs(seed: number): Vec2[] {
  const { data } = makeBlobs(keyFromPath(0, seed), {
    centers: [
      [0, 0],
      [6, 0],
    ],
    counts: [20, 20],
    sd: 0.9,
    shuffle: false,
  })
  return (toArray(data.x) as number[][]).map((r): Vec2 => [r[0], r[1]])
}

/** The centres of k-medoids (PAM) and of k-means (10 restarts), with the labels of each. */
export function medoidsAndMeans(points: Vec2[], k: number, metric: Dissimilarity, seed: number) {
  const medoid = kMedoids.with({ nClusters: k, metric }).fit({ x: points }, { explain: false }).params
  const mean = kMeans
    .with({ nClusters: k, nInit: 10 })
    .fit({ x: points }, { key: keyFromPath(0, seed), explain: false }).params
  return {
    medoids: medoid.medoidIndices.map((i) => points[i]),
    medoidLabels: medoid.labels,
    means: mean.centres.map((c): Vec2 => [c[0], c[1]]),
    meanLabels: mean.labels,
  }
}
