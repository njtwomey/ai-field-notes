/**
 * The k-nearest-neighbour density estimate, f̂(x) = k / (n V_d r_k(x)^d), from the engine's `knnDensity`, as plain
 * arrays for the figures.
 */
import { knnDensity as engineKnnDensity } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

/** The estimate at each query, with the radius r_k of the ball that holds k sample points and their indices. */
export interface KnnDensity {
  readonly density: number[]
  readonly radius: number[]
  readonly neighbours: number[][]
}

/** The k-nearest-neighbour (balloon) density estimate at each query row of a sample's rows (engine `knnDensity`). */
export function knnDensity(data: readonly number[][], queries: readonly number[][], k: number): KnnDensity {
  const r = engineKnnDensity(
    data.map((row) => [...row]),
    queries.map((row) => [...row]),
    { k },
  )
  return { density: Array.from(toFlat(r.density)), radius: Array.from(toFlat(r.radius)), neighbours: r.neighbours }
}
