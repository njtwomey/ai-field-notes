/**
 * The k-nearest-neighbour bias–variance studies behind `NeighbourConsistency` (foundations) and `KnnRates`
 * (rates-and-consistency), in the site's stage worker: one resampling study per (k, n), composed from omai-engine
 * (uniform and normal draws, kNeighboursRegressor and biasVariance).
 */

import { biasVariance, kNeighboursRegressor } from 'omai-engine/learn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'

/** The regression functions on [−1, 1]: sin(πx), or a step of ±0.5 jumping at 0. */
export type Target = 'sine' | 'step'
const TARGETS: Record<Target, (x: number) => number> = {
  sine: (x) => Math.sin(Math.PI * x),
  step: (x) => (x < 0 ? -0.5 : 0.5),
}
/** The evaluation grid: 51 points on [−1, 1]. */
const GRID = toFlat(linspace(-1, 1, 51))
const GRID_ROWS = GRID.map((v) => [v])

/** One study: k-NN regression with k neighbours on `repeats` training sets of n points. */
export interface StudySpec {
  readonly n: number
  readonly k: number
}

/** The settings shared by every study, and the studies to run. */
export interface StudiesInput {
  /** The key path of the training sets: set r of size n is drawn from keyFromPath(0, path, n, r). */
  readonly path: string
  readonly target: Target
  readonly noise: number
  readonly repeats: number
  readonly studies: readonly StudySpec[]
}

/** The grid averages of one study: squared bias, variance and the expected test error (their sum with σ²). */
export interface Totals {
  readonly bias2: number
  readonly variance: number
  readonly error: number
}

/**
 * The bias–variance decomposition of each study by resampling: training set r has x uniform on [−1, 1] and
 * y = f(x) + σε; the k-NN fit is predicted on the grid, and omai's biasVariance decomposes the fits against f.
 */
export function knnStudies(input: StudiesInput, progress: (fraction: number) => void): Totals[] {
  const f = TARGETS[input.target]
  const truth = GRID.map(f)
  return input.studies.map((study, s) => {
    const fits = Array.from({ length: input.repeats }, (_, r) => {
      const g = new Generator(keyFromPath(0, input.path, study.n, r))
      const x = toFlat(g.uniform([study.n], -1, 1))
      const e = toFlat(g.normal([study.n]))
      const y = x.map((v, i) => f(v) + input.noise * e[i])
      const model = kNeighboursRegressor({ nNeighbors: Math.min(study.k, study.n) }).fit({ x: x.map((v) => [v]), y })
      return toFlat(model.predict(GRID_ROWS))
    })
    const bv = biasVariance(fits, truth, input.noise ** 2)
    progress((s + 1) / input.studies.length)
    return { bias2: bv.bias2, variance: bv.variance, error: bv.expected }
  })
}
