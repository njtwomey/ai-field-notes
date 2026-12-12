import { nearestCentres } from 'omai-engine/cluster'
import { kmeansCodebook } from 'omai-engine/numerics/spatial'
import { toArray } from 'omai-engine/tensor'
import type { Vec2 as Point } from '../_shared/centres'

export type State = { centroids: Point[]; labels: number[]; inertia: number; iteration: number; done: boolean }

export function assign(points: Point[], centroids: Point[]) {
  const res = nearestCentres(points, centroids)
  return { labels: res.labels, inertia: res.inertia }
}

/** One Lloyd iteration: move each centroid to the mean of its points (an empty one stays), then reassign. */
export function step(points: Point[], s: State): State {
  const book = kmeansCodebook(points, s.centroids.length, { init: s.centroids, maxIterations: 1 })
  const nextCentroids = (toArray(book.centroids) as number[][]).map((c): Point => [c[0], c[1]])
  let shift = 0
  for (const [j, c] of nextCentroids.entries())
    shift += (c[0] - s.centroids[j][0]) ** 2 + (c[1] - s.centroids[j][1]) ** 2
  return {
    centroids: nextCentroids,
    labels: Array.from(book.assignments),
    inertia: book.inertia,
    iteration: s.iteration + 1,
    done: shift <= 1e-12,
  }
}
