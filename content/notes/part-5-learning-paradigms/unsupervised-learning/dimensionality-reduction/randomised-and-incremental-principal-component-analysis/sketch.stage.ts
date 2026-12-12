/**
 * The randomised SVD study of the randomised and incremental PCA note, run in the stage worker: the spectral error of
 * omai's `randomizedSvd` at target rank k, for a fixed oversampling p and 0 … `maxPower` power iterations, for
 * several independent sketches, relative to the optimum σ_{k+1} (Eckart–Young).
 */
import { randomizedSvd, svdvals } from 'omai-engine/numerics/linalg'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { lowRankPlusNoise } from '../_shared/pca-studies'

export interface SketchInput {
  /** Rows, columns, the planted rank and its decay, as `lowRankPlusNoise`. */
  n: number
  d: number
  planted: number
  decay: number
  /** Target rank k, oversampling p, the largest number of power iterations, and the number of sketches. */
  rank: number
  oversample: number
  maxPower: number
  sketches: number
  seed: number
}

export interface SketchResult {
  /** The singular values of A, largest first. */
  spectrum: number[]
  /** ratio[s][q] = ‖A − A_k‖₂ / σ_{k+1} for sketch s after q power iterations. */
  ratio: number[][]
}

/** Spectral errors of randomised rank-k SVDs of one low-rank-plus-noise matrix, relative to the optimum. */
export function sketchErrors(input: SketchInput, progress?: (fraction: number) => void): SketchResult {
  const { n, d, planted, decay, rank, oversample, maxPower, sketches, seed } = input
  const a = lowRankPlusNoise(seed, { n, d, rank: planted, scale: 20, decay, noise: 0.1 })
  const spectrum = Array.from(toFlat(svdvals(a)))
  const best = spectrum[rank] ?? 0
  const ratio: number[][] = []
  for (let s = 0; s < sketches; s++) {
    const row: number[] = []
    for (let q = 0; q <= maxPower; q++) {
      // The same Gaussian sketch for every q: only the power iterations change.
      const r = randomizedSvd(a, rank, { oversample, powerIterations: q, key: keyFromPath(0, 'sketch', seed, s) })
      const u = toArray(r.u) as number[][]
      const sv = toFlat(r.s)
      const vh = toArray(r.vh) as number[][]
      const residual = a.map((ai, i) => ai.map((v, j) => v - u[i].reduce((t, uic, c) => t + uic * sv[c] * vh[c][j], 0)))
      row.push((toFlat(svdvals(residual))[0] ?? 0) / best)
    }
    ratio.push(row)
    progress?.((s + 1) / sketches)
  }
  return { spectrum, ratio }
}
