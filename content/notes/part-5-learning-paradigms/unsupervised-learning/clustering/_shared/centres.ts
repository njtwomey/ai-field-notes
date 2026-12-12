/** Starting centres for k-means and Gaussian mixtures: k distinct data points at random, or k-means++. */
import { initialCentres as randomRows, kmeansPlusPlus } from 'omai-engine/cluster'
import { keyFromPath } from 'omai-engine/random'

/** A point in the plane. */
export type Vec2 = [number, number]

export type CentreInit = 'random' | 'kmeans++'

export const CENTRE_INIT_OPTIONS = [
  { value: 'random', label: 'random' },
  { value: 'kmeans++', label: 'k-means++' },
] as const satisfies readonly { value: CentreInit; label: string }[]

/** k starting centres chosen from the data: distinct points drawn uniformly, or by k-means++ (omai). */
export function initialCentres(points: Vec2[], k: number, init: CentreInit, seed: number): Vec2[] {
  const key = keyFromPath(0, seed)
  const m = Math.min(k, points.length)
  if (m < 1) return []
  // Plain k-means++ (one candidate per pick), as before; omai's default is scikit-learn's greedy variant.
  const centres =
    init === 'kmeans++' && points.length >= k
      ? kmeansPlusPlus(points, k, { key, nLocalTrials: 1 }).centres
      : randomRows(points, m, 'random', key)
  return centres.map((c) => [c[0], c[1]])
}
