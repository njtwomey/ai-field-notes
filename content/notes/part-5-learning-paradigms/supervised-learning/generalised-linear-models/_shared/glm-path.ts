/**
 * Regularised GLM paths for the regularised-generalised-linear-models note: elastic-net logistic and Poisson
 * regressions on a grid of penalties with K-fold cross-validated deviance, from the engine's `cvGlmPath` (warm-started
 * IRLS with coordinate descent inside for an L1 part, as glmnet; best and one-standard-error penalties).
 */

import { families } from 'omai-engine/dists'
import { alphaMax, cvGlmPath, designOf, fitLinear, linearModelDefaults, logGrid } from 'omai-engine/linear'
import { keyFromPath, normal, split, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

const flat = (v: Parameters<typeof toFlat>[0]): number[] => Array.from(toFlat(v))

export type PathFamily = 'binomial' | 'poisson'

/** The true coefficients of the eight features: three active, five null. */
export const TRUE_COEF: Record<PathFamily, number[]> = {
  binomial: [1, -0.8, 0.6, 0, 0, 0, 0, 0],
  poisson: [0.5, -0.4, 0.3, 0, 0, 0, 0, 0],
}
const INTERCEPT: Record<PathFamily, number> = { binomial: 0, poisson: 0.5 }

/**
 * n rows of eight standard-normal features with AR(1) correlation ρ between neighbours (x_j = ρ x_{j−1} + √(1−ρ²) e_j),
 * and a binary or count response from the true coefficients with the canonical link.
 */
export function pathData(family: PathFamily, n: number, rho: number, seed: number): { x: number[][]; y: number[] } {
  const d = 8
  const [ke, ky] = split(keyFromPath(41, seed), 2)
  const e = flat(normal(ke, [n, d]))
  const x = Array.from({ length: n }, (_, i) => {
    const row: number[] = []
    for (let j = 0; j < d; j++) {
      const ej = e[i * d + j] ?? 0
      row.push(j === 0 ? ej : rho * (row[j - 1] ?? 0) + Math.sqrt(1 - rho * rho) * ej)
    }
    return row
  })
  const eta = x.map((r) => r.reduce((s, v, j) => s + v * (TRUE_COEF[family][j] ?? 0), INTERCEPT[family]))
  if (family === 'binomial') {
    const u = flat(uniform(ky, [n]))
    return { x, y: eta.map((h, i) => ((u[i] ?? 1) < 1 / (1 + Math.exp(-h)) ? 1 : 0)) }
  }
  return { x, y: flat(families.poisson().distribution(eta.map(Math.exp)).sample(ky)) }
}

/** Inputs of {@link regularisedStudy}. */
export type PathInput = { family: PathFamily; n: number; rho: number; l1Ratio: number; folds: number; seed: number }

/** What {@link regularisedStudy} returns. */
export type PathResult = {
  /** Penalties, decreasing, and their base-10 logarithms. */
  alphas: number[]
  logAlphas: number[]
  /** coefs[i][j]: feature j at alphas[i]. */
  coefs: number[][]
  /** Mean held-out deviance per observation and its standard error at each penalty. */
  cvMean: number[]
  cvSe: number[]
  best: number
  oneSe: number
  /** The unpenalised maximum-likelihood coefficients, for comparison. */
  mle: number[]
}

const GRID = 30

/** The path on the full data and its cross-validated deviance. */
export function regularisedStudy(input: PathInput, progress: (f: number) => void = () => {}): PathResult {
  const { family, n, rho, l1Ratio, folds, seed } = input
  const { x, y } = pathData(family, n, rho, seed)
  // The smallest penalty at which every coefficient is zero, max_j |Σ_i x_ij (y_i − ȳ)| / (n · l1Ratio), is the same
  // for the canonical-link GLM as for least squares; the grid runs three decades down from it.
  const top = alphaMax(designOf({ x, y }, 'regularisedStudy'), l1Ratio, true) * 1.0001
  const alphas = logGrid(top, 1e-3, GRID)
  // Columns are already on unit scale, so the penalty is applied to them as they are.
  const cv = cvGlmPath(
    { x, y },
    { family, l1Ratio, alphas, standardise: false, folds, key: keyFromPath(42, seed), maxIter: 200, tol: 1e-6 },
  )
  const mle = fitLinear({ x, y }, linearModelDefaults({ family, alpha: 0 }), {}, 'glmPath')
  progress(1)
  return {
    alphas,
    logAlphas: alphas.map(Math.log10),
    coefs: alphas.map((_, i) => cv.path.coefs.map((c) => c[i] ?? 0)),
    cvMean: [...cv.cvMean],
    cvSe: [...cv.cvSe],
    best: cv.best,
    oneSe: cv.oneSe,
    mle: Array.from(mle.solution.coef),
  }
}
