/**
 * The graphical-lasso figure's study, composed from omai-engine: a sparse precision matrix with a known graph, a
 * standardised Gaussian sample from it, the penalty path of omai's graphical lasso with the extended BIC along it, and
 * the partial correlations each fit implies.
 */
import { graphicalLasso, precisionGraph, selectGraphicalLassoPenalty } from 'omai-engine/covariance'
import { inv } from 'omai-engine/numerics/linalg'
import { toArray } from 'omai-engine/tensor'
import { gaussianRows, sampleCovariance, type Matrix } from './covariance'

/** A ring of `p` variables, each joined to its two neighbours (partial correlation `ring`), plus chords. */
export function ringPrecision(p: number, ring: number, chords: readonly (readonly [number, number])[], chord: number) {
  const theta: Matrix = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => (i === j ? 1 : 0)))
  for (let i = 0; i < p; i++) {
    const j = (i + 1) % p
    theta[i][j] = theta[j][i] = -ring
  }
  for (const [a, b] of chords) theta[a][b] = theta[b][a] = -chord
  return { precision: theta, covariance: toArray(inv(theta)) as Matrix, graph: precisionGraph(theta) }
}

/** The columns of `x` divided by their standard deviations (divisor n), so the sample covariance is a correlation matrix. */
export function standardise(x: Matrix): Matrix {
  const n = x.length
  const p = x[0]?.length ?? 0
  const sd = Array.from({ length: p }, (_, j) => {
    const mean = x.reduce((s, r) => s + r[j], 0) / n
    return Math.sqrt(x.reduce((s, r) => s + (r[j] - mean) ** 2, 0) / n)
  })
  return x.map((r) => r.map((v, j) => v / sd[j]))
}

/** The partial correlation −θᵢⱼ / √(θᵢᵢ θⱼⱼ) of every pair i < j, in row-major order of the upper triangle. */
export function partialCorrelations(theta: Matrix): number[] {
  const out: number[] = []
  for (let i = 0; i < theta.length; i++)
    for (let j = i + 1; j < theta.length; j++) out.push(-theta[i][j] / Math.sqrt(theta[i][i] * theta[j][j]))
  return out
}

/** The pairs i < j in the order of {@link partialCorrelations}. */
export const pairs = (p: number): [number, number][] =>
  Array.from({ length: p }, (_, i) =>
    Array.from({ length: p - i - 1 }, (_, k): [number, number] => [i, i + k + 1]),
  ).flat()

/** One penalty path of the graphical lasso on a standardised sample. */
export interface GlassoStudy {
  /** The sample correlation matrix. */
  readonly s: Matrix
  /** The penalties, descending, from the largest off-diagonal |sᵢⱼ| (empty graph) to 2% of it. */
  readonly alphas: number[]
  /** Partial correlations of each pair at each penalty: [pairs][alphas]. */
  readonly paths: number[][]
  /** Number of edges at each penalty. */
  readonly edges: number[]
  /** The penalty chosen by the extended BIC. */
  readonly chosen: number
}

/**
 * Draws `n` rows from N(0, covariance), standardises them and runs omai's `selectGraphicalLassoPenalty` with the extended
 * BIC on a grid of `count` log-spaced penalties (each fit warm-started from the previous one).
 */
export function glassoStudy(covariance: Matrix, n: number, seed: number, gamma: number, count = 30): GlassoStudy {
  const x = standardise(gaussianRows(seed, n, covariance))
  const s = sampleCovariance(x)
  const p = s.length
  let top = 0
  for (let i = 0; i < p; i++) for (let j = 0; j < i; j++) top = Math.max(top, Math.abs(s[i][j]))
  const alphas = Array.from({ length: count }, (_, k) => top * 0.02 ** (k / (count - 1)))
  const selection = selectGraphicalLassoPenalty(x, { method: 'ebic', alphas, gamma })
  const partials = selection.precisions.map(partialCorrelations)
  const paths = partials[0].map((_, k) => partials.map((row) => row[k]))
  return { s, alphas: selection.alphas, paths, edges: selection.edges, chosen: selection.alpha }
}

/** The graphical lasso at one penalty: the precision matrix and its graph. */
export function glassoAt(s: Matrix, alpha: number) {
  const fit = graphicalLasso(s, alpha, { maxIter: 200 })
  return { precision: fit.precision, graph: precisionGraph(fit.precision, 1e-8) }
}
