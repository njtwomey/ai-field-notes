/**
 * The ridge-selection figure's study, composed on omai: a collinear training set and a large fresh test set from
 * `collinear.ts`, omai's `ridgeLoo` for the leave-one-out and GCV scores of every penalty from one SVD, `ridgePath`
 * for the coefficients, and `svdvals` of the centred inputs for the shrinkage factors d²/(d² + λ).
 */
import { ridgeLoo, ridgePath } from 'omai-engine/linear'
import { svdvals } from 'omai-engine/numerics/linalg'
import { toFlat } from 'omai-engine/tensor'
import { collinearDesign, collinearSample } from './collinear'

/** Penalties from 10³ down to 10⁻³, log-spaced. */
export const RIDGE_LAMBDAS = Array.from({ length: 121 }, (_, k) => 10 ** (3 - (6 * k) / 120))
/** Population variance along the ten principal directions: 10, 5, 2.5, …, halving each time. */
export const RIDGE_SPECTRUM = Array.from({ length: 10 }, (_, j) => 10 * 0.5 ** j)
/** Signal of size 1 along every principal direction, with alternating signs. */
const SIGNAL = RIDGE_SPECTRUM.map((_, j) => (j % 2 === 0 ? 1 : -1))
const TEST_ROWS = 2000

export interface RidgeSelection {
  lambdas: number[]
  /** Leave-one-out and GCV mean squared errors, and test error on fresh rows, per penalty. */
  loo: number[]
  gcv: number[]
  test: number[]
  /** Degrees of freedom per penalty, the intercept's 1 included. */
  df: number[]
  /** Singular values of the centred training inputs, decreasing. */
  singular: number[]
  bestGcv: number
  bestTest: number
}

const argmin = (v: number[]) => v.reduce((best, x, k) => (x < v[best] ? k : best), 0)

/** The study for n training rows with noise standard deviation σ; seed picks the design and the draws. */
export function ridgeSelection(n: number, noise: number, seed: number): RidgeSelection {
  const design = collinearDesign(seed, RIDGE_SPECTRUM, SIGNAL)
  const train = collinearSample(design, n, noise, seed, 0)
  const test = collinearSample(design, TEST_ROWS, noise, seed, 1)
  const scores = ridgeLoo(train, RIDGE_LAMBDAS, { fitIntercept: true })
  const path = ridgePath(train, RIDGE_LAMBDAS, true)
  const p = RIDGE_SPECTRUM.length
  const xMean = Array.from({ length: p }, (_, j) => train.x.reduce((s, row) => s + row[j], 0) / n)
  const yMean = train.y.reduce((s, v) => s + v, 0) / n
  const testError = path.coefs.map((w) => {
    const b = yMean - xMean.reduce((s, m, j) => s + m * w[j], 0)
    return (
      test.x.reduce((s, row, i) => s + (test.y[i] - b - row.reduce((a, v, j) => a + v * w[j], 0)) ** 2, 0) / TEST_ROWS
    )
  })
  const centred = train.x.map((row) => row.map((v, j) => v - xMean[j]))
  return {
    lambdas: RIDGE_LAMBDAS,
    loo: [...scores.loo],
    gcv: [...scores.gcv],
    test: testError,
    df: [...scores.df],
    singular: toFlat(svdvals(centred)),
    bestGcv: argmin([...scores.gcv]),
    bestTest: argmin(testError),
  }
}
