/**
 * Principal-component and partial-least-squares regression on collinear designs from `collinear.ts`, for the PCR and
 * PLS figure: omai's `pca` for the principal directions and scores, `lstsq` for the regression on them,
 * `plsRegression` (NIPALS) for PLS, and `ridgePath` with `ridgeDegreesOfFreedom` for ridge on the same data.
 */
import { pca, plsRegression } from 'omai-engine/decomposition'
import { ridgeDegreesOfFreedom } from 'omai-engine/learn'
import { ridgePath } from 'omai-engine/linear'
import { lstsq, svdvals } from 'omai-engine/numerics/linalg'
import { toArray, toFlat } from 'omai-engine/tensor'
import { collinearDesign, collinearSample } from './collinear'

const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length
const unit = (v: number[]) => {
  const s = Math.hypot(...v)
  return v.map((x) => x / s)
}

/** The first PCR and PLS directions (unit vectors) of a two-feature problem, with its rows. */
export function firstDirections(
  w: [number, number],
  n: number,
  noise: number,
  seed: number,
): { x: number[][]; y: number[]; pcr: number[]; pls: number[] } {
  // Variances 1 and 0.15 along the principal axes; the coefficients are set directly in x-space below.
  const design = collinearDesign(seed, [1, 0.15], [0, 0])
  const { x } = collinearSample(design, n, 0, seed, 0)
  const eps = collinearSample(design, n, 1, seed, 1).y
  const y = x.map((row, i) => row[0] * w[0] + row[1] * w[1] + noise * eps[i])
  const pc = pca.with({ nComponents: 1 }).fit({ x }).params.components[0]
  const pl = plsRegression
    .with({ nComponents: 1, scale: false })
    .fit({ x, y })
    .params.xWeights.map((r) => r[0])
  // Orient both towards the true coefficients so the arrows are comparable.
  const orient = (v: number[]) => (v[0] * w[0] + v[1] * w[1] < 0 ? v.map((c) => -c) : v)
  return { x, y, pcr: orient(unit(pc)), pls: orient(unit(pl)) }
}

export interface ComponentStudy {
  /** Components k = 0 … p and the fresh-data error of PCR and PLS with k components (k = 0 predicts the mean). */
  components: number[]
  pcr: number[]
  pls: number[]
  /** Ridge along its path: degrees of freedom of the coefficients and fresh-data error. */
  ridgeDf: number[]
  ridge: number[]
  /** Fresh-data error of the true coefficients: the noise variance, the floor. */
  floor: number
}

/** Population variances 10, 5, 2.5, …, along ten principal directions. */
export const COMPONENT_SPECTRUM = Array.from({ length: 10 }, (_, j) => 10 * 0.5 ** j)
const TEST_ROWS = 2000
const RIDGE_LAMBDAS = Array.from({ length: 61 }, (_, k) => 10 ** (4 - (7 * k) / 60))

/**
 * Fresh-data error against model size when all the signal (size 3) lies along principal direction m (1-based):
 * PCR and PLS with k = 0 … 10 components, and ridge against its degrees of freedom.
 */
export function componentStudy(m: number, n: number, noise: number, seed: number): ComponentStudy {
  const p = COMPONENT_SPECTRUM.length
  const design = collinearDesign(
    seed,
    COMPONENT_SPECTRUM,
    COMPONENT_SPECTRUM.map((_, j) => (j === m - 1 ? 3 : 0)),
  )
  const train = collinearSample(design, n, noise, seed, 2)
  const test = collinearSample(design, TEST_ROWS, noise, seed, 3)
  const mse = (pred: number[]) => mean(test.y.map((v, i) => (v - pred[i]) ** 2))
  const yMean = mean(train.y)
  const pcr = [mse(test.y.map(() => yMean))]
  const pls = [pcr[0]]
  for (let k = 1; k <= p; k++) {
    const fit = pca.with({ nComponents: k }).fit({ x: train.x })
    const scores = toArray(fit.transform(train.x)) as number[][]
    const coef = toFlat(
      lstsq(
        scores.map((r) => [...r, 1]),
        train.y,
      ),
    )
    const testScores = toArray(fit.transform(test.x)) as number[][]
    pcr.push(mse(testScores.map((r) => r.reduce((s, v, j) => s + v * coef[j], coef[k]))))
    const plsFit = plsRegression.with({ nComponents: k, scale: false }).fit({ x: train.x, y: train.y })
    const predicted = plsFit.predict?.(test.x)
    pls.push(predicted ? mse(toFlat(predicted)) : NaN)
  }
  const path = ridgePath(train, RIDGE_LAMBDAS, true)
  const xMean = Array.from({ length: p }, (_, j) => mean(train.x.map((r) => r[j])))
  const ridge = path.coefs.map((w) => {
    const b = yMean - xMean.reduce((s, v, j) => s + v * w[j], 0)
    return mse(test.x.map((r) => r.reduce((s, v, j) => s + v * w[j], b)))
  })
  const singular = toFlat(svdvals(train.x.map((r) => r.map((v, j) => v - xMean[j]))))
  return {
    components: Array.from({ length: p + 1 }, (_, k) => k),
    pcr,
    pls,
    ridgeDf: RIDGE_LAMBDAS.map((l) => ridgeDegreesOfFreedom(singular, l, true)),
    ridge,
    floor: noise * noise,
  }
}
