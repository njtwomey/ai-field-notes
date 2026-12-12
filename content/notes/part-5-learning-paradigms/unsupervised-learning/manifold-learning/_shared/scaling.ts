/**
 * SMACOF walk-throughs for the multidimensional-scaling figure: the iris measurements, their Euclidean
 * dissimilarities, and the engine's traced SMACOF from a chosen start, every configuration kept.
 */
import { iris } from 'omai-engine/datasets'
import { classicalMds, smacofAlgorithm } from 'omai-engine/manifold'
import { pdist, squareform } from 'omai-engine/numerics/geometry'
import { keyFromPath, uniform } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The 150 iris flowers: four measurements in cm, the species index (0 setosa, 1 versicolor, 2 virginica). */
export function irisDissimilarities(): { delta: number[][]; species: number[] } {
  const data = iris()
  const x = toArray(data.x) as number[][]
  return { delta: toArray(squareform(pdist(x))) as number[][], species: Array.from(toFlat(data.y)) }
}

/** A SMACOF run: the configuration and raw stress after each Guttman transform (index 0 is the start). */
export type SmacofTrace = { configurations: number[][][]; stress: number[] }

/**
 * Metric SMACOF in two dimensions from a uniform random start on [0, 1)^2 (scikit-learn's default) or from the classical
 * MDS solution, for at most `maxSteps` Guttman transforms (it stops earlier when the relative decrease is below 1e-9).
 */
export function smacofTrace(
  delta: number[][],
  start: 'random' | 'classical',
  seed: number,
  maxSteps: number,
): SmacofTrace {
  const n = delta.length
  const init =
    start === 'classical'
      ? classicalMds(delta, 2).embedding
      : (toArray(uniform(keyFromPath(0, seed), [n, 2])) as number[][])
  const configurations: number[][][] = []
  const stress: number[] = []
  for (const { state } of iterate(smacofAlgorithm(delta.flat(), init, { eps: 1e-9 }), { maxSteps })) {
    configurations.push(state.x.map((r) => [r[0], r[1]]))
    stress.push(state.stress)
  }
  return { configurations, stress }
}
