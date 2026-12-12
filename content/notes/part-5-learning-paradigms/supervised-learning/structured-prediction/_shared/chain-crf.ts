/**
 * Linear-chain inference in the notation of Twomey, Diethe & Flach (2016): node potentials ψ_n (vectors over labels) and
 * edge potentials Ψ_n (matrices linking positions n and n+1). Positions are 0-based in code, 1-based in the notes. The
 * recursions are omai-engine's (`forwardBackward`, `viterbi` on a `ChainModel` of log potentials, and
 * `lowRankApproximation`); this module only translates the figures' potentials into the engine's chain.
 */
import { forwardBackward as chainForwardBackward, viterbi as chainViterbi, type ChainModel } from 'omai-engine/pgm'
import { lowRankApproximation } from 'omai-engine/numerics/linalg'
import { toArray } from 'omai-engine/tensor'

export type Vec = number[]
export type Mat = number[][]

/** The chain in log space: log ψ_n as the unary terms, log Ψ_n as the step-dependent transitions, no initial term. */
const chainOf = (psi: Vec[], edge: Mat[]): ChainModel => ({
  logInitial: psi[0].map(() => 0),
  logTransition: edge.map((m) => m.map((row) => row.map(Math.log))),
  logEmission: psi.map((p) => p.map(Math.log)),
})

export type Inference = {
  /** marginals[n][y] = P(Y_n = y | x). */
  marginals: Vec[]
  /** log Z, the log of the sum of Π ψ Ψ over every label sequence. */
  logZ: number
}

/** Forward–backward on the chain: every marginal P(Y_n = y | x) and the log partition function. */
export function forwardBackward(psi: Vec[], edge: Mat[]): Inference {
  const r = chainForwardBackward(chainOf(psi, edge), { pairwise: false })
  return { marginals: r.posteriors, logZ: r.logLikelihood }
}

/** The most probable label sequence (max-product in log space), and its log score log Π ψ Ψ. */
export function viterbi(psi: Vec[], edge: Mat[]): { path: number[]; score: number } {
  const r = chainViterbi(chainOf(psi, edge))
  return { path: r.path, score: r.logProbability }
}

/**
 * Best rank-1 approximation σ u vᵀ of a positive matrix (Eckart–Young, by the engine's SVD). For a positive matrix the
 * leading singular vectors are positive (Perron–Frobenius), so the result is again a valid potential.
 */
export const rankOne = (m: Mat): Mat => toArray(lowRankApproximation(m, 1)) as Mat
