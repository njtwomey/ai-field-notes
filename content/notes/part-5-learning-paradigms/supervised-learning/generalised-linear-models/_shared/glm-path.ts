/**
 * Regularised GLM paths for the regularised-generalised-linear-models note: elastic-net logistic and Poisson
 * regressions on a grid of penalties, warm-started along the grid, each solved by the engine's penalised GLM core
 * (`fitLinear`: IRLS with coordinate descent inside for an L1 part, as glmnet), with K-fold cross-validated deviance
 * from the engine's `kFold` splitter and `curveOf` (best and one-standard-error penalties). `glmPath` stands in for
 * the missing engine function of that name (OMAI_ENGINE_GAPS.md).
 */

import { families } from 'omai-engine/dists'
import { kFold } from 'omai-engine/learn/model-selection'
import { alphaMax, curveOf, designOf, fitLinear, linearModelDefaults, logGrid } from 'omai-engine/linear'
import { keyFromPath, normal, split, uniform } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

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

/** Coefficients along a decreasing penalty grid, each fit warm-started at the previous one. */
export function glmPath(
  x: number[][],
  y: readonly number[],
  family: PathFamily,
  l1Ratio: number,
  alphas: readonly number[],
): { coefs: number[][]; intercepts: number[] } {
  const coefs: number[][] = []
  const intercepts: number[] = []
  let start: { coef: number[]; intercept: number } | undefined
  for (const alpha of alphas) {
    const h = linearModelDefaults({ family, alpha, l1Ratio, maxIter: 200, tol: 1e-6 })
    const fit = fitLinear({ x, y: y as number[] }, h, start ? { start } : {}, 'glmPath')
    start = { coef: Array.from(fit.solution.coef), intercept: fit.solution.intercept }
    coefs.push(start.coef)
    intercepts.push(start.intercept)
  }
  return { coefs, intercepts }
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
  const full = glmPath(x, y, family, l1Ratio, alphas)
  progress(1 / (folds + 2))
  const fam = family === 'binomial' ? families.binomial() : families.poisson()
  const splits = kFold(folds, { shuffle: true }).split({ n }, keyFromPath(42, seed))
  const scores: number[][] = alphas.map(() => [])
  splits.forEach((fold, f) => {
    const pick = <T>(v: readonly T[], idx: Int32Array) => Array.from(idx, (i) => v[i] as T)
    const xTrain = pick(x, fold.train)
    const yTrain = pick(y, fold.train)
    const xTest = pick(x, fold.test)
    const yTest = pick(y, fold.test)
    const path = glmPath(xTrain, yTrain, family, l1Ratio, alphas)
    path.coefs.forEach((c, i) => {
      const eta = xTest.map((r) => r.reduce((s, v, j) => s + v * (c[j] ?? 0), path.intercepts[i] ?? 0))
      const mu = family === 'binomial' ? eta.map((h) => 1 / (1 + Math.exp(-h))) : eta.map(Math.exp)
      scores[i]?.push(item(fam.deviance(yTest, mu)) / yTest.length)
    })
    progress((f + 2) / (folds + 2))
  })
  const curve = curveOf('alpha', alphas, scores, false, { penalty: true, scoreName: 'held-out deviance' })
  const mle = fitLinear({ x, y }, linearModelDefaults({ family, alpha: 0 }), {}, 'glmPath')
  progress(1)
  return {
    alphas,
    logAlphas: alphas.map(Math.log10),
    coefs: full.coefs,
    cvMean: [...curve.meanScores],
    cvSe: [...curve.standardErrors],
    best: curve.best ?? alphas[GRID - 1] ?? 0,
    oneSe: curve.oneStandardError ?? curve.best ?? 0,
    mle: Array.from(mle.solution.coef),
  }
}
