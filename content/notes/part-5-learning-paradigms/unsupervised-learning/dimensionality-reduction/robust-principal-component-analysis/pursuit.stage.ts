/**
 * Principal component pursuit of the synthetic surveillance clip, run in the stage worker, beside the rank-2
 * truncated SVD of the same frames (omai's `lowRankApproximation`), the classical PCA background.
 */
import { lowRankApproximation } from 'omai-engine/numerics/linalg'
import { toArray } from 'omai-engine/tensor'
import { principalComponentPursuit, surveillanceVideo } from '../_shared/low-rank'

export interface PursuitInput {
  seed: number
  corruption: number
  /** λ = scale / √max(pixels, frames). */
  scale: number
}

export interface PursuitOutput {
  observed: number[][]
  background: number[][]
  low: number[][]
  sparse: number[][]
  pca: number[][]
  singularValues: number[]
  iterations: number
  converged: boolean
  /** The share of entries that are covered by the block or corrupted. */
  supportShare: number
  height: number
  width: number
  frames: number
}

/** Decompose one clip: L and S by principal component pursuit, and the rank-2 SVD background. */
export function pursueVideo(input: PursuitInput): PursuitOutput {
  const video = surveillanceVideo(input.seed, { corruption: input.corruption })
  const m = video.observed
  const lambda = input.scale / Math.sqrt(Math.max(m.length, m[0].length))
  const fit = principalComponentPursuit(m, { lambda, tol: 1e-4, maxIter: 300 })
  const covered = video.support.flat().filter(Boolean).length
  return {
    observed: m,
    background: video.background,
    low: fit.low,
    sparse: fit.sparse,
    pca: toArray(lowRankApproximation(m, 2)) as number[][],
    singularValues: fit.singularValues,
    iterations: fit.iterations,
    converged: fit.converged,
    supportShare: covered / (m.length * m[0].length),
    height: video.height,
    width: video.width,
    frames: video.frames,
  }
}
