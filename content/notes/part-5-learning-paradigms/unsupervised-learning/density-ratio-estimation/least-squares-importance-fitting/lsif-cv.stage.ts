/**
 * uLSIF's five-fold cross-validated score over a grid of kernel widths σ and penalties λ, run in the stage worker:
 * at a thousand points and a hundred centres the grid takes seconds.
 */
import { ulsifScores } from '../_shared/ratio'

export interface LsifCvInput {
  readonly xp: readonly number[]
  readonly xq: readonly number[]
  readonly centres: readonly number[]
  readonly logSigma: readonly number[]
  readonly logLambda: readonly number[]
}

export interface LsifCv {
  /** log₁₀ of each score's excess over the lowest, rows following λ and columns σ. */
  readonly gap: number[][]
  /** The (log σ, log λ) pair with the lowest score, and that score. */
  readonly best: { readonly logSigma: number; readonly logLambda: number; readonly score: number }
}

export function lsifCv(input: LsifCvInput, progress: (fraction: number) => void): LsifCv {
  const { logSigma, logLambda } = input
  const bySigma = ulsifScores(
    input.xp,
    input.xq,
    input.centres,
    logSigma.map((v) => 10 ** v),
    logLambda.map((v) => 10 ** v),
  )
  // Rows follow λ (the y axis), columns σ (the x axis).
  const z = logLambda.map((_, j) => logSigma.map((_, i) => bySigma[i][j]))
  let best = { i: 0, j: 0 }
  z.forEach((row, j) => row.forEach((v, i) => v < z[best.j][best.i] && (best = { i, j })))
  const low = z[best.j][best.i]
  // The scores span orders of magnitude, so the map shows log₁₀ of the gap to the lowest one.
  const gap = z.map((row) => row.map((v) => Math.log10(v - low + 1e-3)))
  progress(1)
  return { gap, best: { logSigma: logSigma[best.i], logLambda: logLambda[best.j], score: low } }
}
