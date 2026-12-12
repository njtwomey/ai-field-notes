/**
 * The k-nearest-neighbour density estimate, f̂(x) = k / (n V_d r_k(x)^d), composed from the engine's neighbour search.
 * Stands in for a missing engine function (OMAI_ENGINE_GAPS.md, density-estimation-1: `kNearestNeighbourDensity`).
 */
import { neighbourIndex } from 'omai-engine/learn'
import { gamma } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'

/** The volume of the unit ball in d dimensions, π^(d/2) / Γ(d/2 + 1): 2 on the line, π in the plane. */
export function unitBallVolume(d: number): number {
  return Math.PI ** (d / 2) / item(gamma(d / 2 + 1))
}

/** The estimate at each query, with the radius r_k of the ball that holds k sample points and their indices. */
export interface KnnDensity {
  readonly density: number[]
  readonly radius: number[]
  readonly neighbours: number[][]
}

/**
 * The k-nearest-neighbour (balloon) density estimate at each query row.
 *
 * @param data - The sample, rows `[n, d]`.
 * @param queries - Where to estimate, rows `[m, d]`.
 * @param k - The neighbour count, 1 ≤ k ≤ n.
 * @returns The density k / (n V_d r^d), the radius r of the k-th neighbour and the k neighbours of each query.
 */
export function knnDensity(data: readonly number[][], queries: readonly number[][], k: number): KnnDensity {
  const n = data.length
  const d = data[0]?.length ?? 1
  const volume = unitBallVolume(d)
  const hits = neighbourIndex(data.map((r) => [...r])).nearest(
    queries.map((r) => [...r]),
    k,
  )
  const radius = hits.map((h) => h.distances[h.distances.length - 1] ?? Number.NaN)
  return {
    density: radius.map((r) => k / (n * volume * r ** d)),
    radius,
    neighbours: hits.map((h) => [...h.indices]),
  }
}
