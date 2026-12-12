/**
 * One sample fitted by four model families for the supervised-learning overview: a parametric polynomial (omai's
 * `linearModel` on polynomial features), kernel ridge regression (`kernelRidge`), a CART regression tree
 * (`decisionTreeRegressor`) and Gaussian-process regression (`gpRegression`) with its hyperparameters set by the
 * marginal likelihood. Every fit is an omai-engine call; this module builds the sample, adds the movable point and
 * measures how far each fit moves when that point is added.
 */
import { curve } from 'omai-engine/datasets'
import { gpRegression } from 'omai-engine/gp'
import { kernelRidge } from 'omai-engine/kernel-methods'
import { hyperparameters, rbfKernel, scaleKernel, sumKernel, whiteNoiseKernel } from 'omai-engine/kernels'
import { linearModel } from 'omai-engine/linear'
import { polyvander } from 'omai-engine/numerics/polynomial'
import { keyFromPath } from 'omai-engine/random'
import { mul, sin, toArray, toFlat } from 'omai-engine/tensor'
import { decisionTreeRegressor } from 'omai-engine/trees'

/** The range of x. */
export const X_RANGE: [number, number] = [0, 1]
/** The noise standard deviation of the sample. */
export const NOISE = 0.25
/** The evaluation grid on [0, 1]. */
export const GRID = Array.from({ length: 201 }, (_, k) => k / 200)
const GRID_ROWS = GRID.map((v) => [v])

/** The regression function f(x) = sin(2 pi x). */
export const trueMean = (x: number): number => Math.sin(2 * Math.PI * x)

/** A fit traced on {@link GRID}; the band and the fitted noise standard deviation only for the Gaussian process. */
export interface Curve {
  readonly y: number[]
  readonly lower?: number[]
  readonly upper?: number[]
  readonly noiseSd?: number
}

/** The family knobs: polynomial degree, kernel length scale, tree depth. */
export interface FamilyKnobs {
  readonly degree: number
  readonly lengthScale: number
  readonly depth: number
}

/** The four family names, in the order of the panels. */
export type Family = 'parametric' | 'kernel' | 'tree' | 'probabilistic'
export const FAMILIES: readonly Family[] = ['parametric', 'kernel', 'tree', 'probabilistic']

/** n points from omai's `curve` generator: x uniform on [0, 1], y = sin(2 pi x) + noise, noise ~ N(0, NOISE²). */
export function sample(seed: number, n: number): { x: number[]; y: number[] } {
  const d = curve(keyFromPath(seed, 0), { fn: (x) => sin(mul(x, 2 * Math.PI)), range: X_RANGE, n, noise: NOISE }).data
  return { x: toFlat(d.x), y: toFlat(d.y) }
}

/** Polynomial features u, u², …, u^degree of u = 2x − 1 (the constant column is dropped: it is the model's intercept). */
const features = (x: readonly number[], degree: number): number[][] =>
  (
    toArray(
      polyvander(
        x.map((v) => 2 * v - 1),
        degree,
      ),
    ) as number[][]
  ).map((row) => row.slice(1))

/** Least squares on a polynomial of the given degree (omai's `linearModel`, Gaussian family, no penalty). */
function polynomialCurve(x: readonly number[], y: readonly number[], degree: number): Curve {
  const fit = linearModel({ family: 'gaussian', alpha: 0 }).fit({ x: features(x, degree), y: [...y] })
  return { y: toFlat(fit.predict(features(GRID, degree))) }
}

/** Kernel ridge regression with a Gaussian kernel exp(−(x − x')² / 2ℓ²) and penalty 0.1 (omai's `kernelRidge`). */
function kernelCurve(x: readonly number[], y: readonly number[], lengthScale: number): Curve {
  const fit = kernelRidge.with({ kernel: rbfKernel({ lengthScale }), alpha: 0.1 }).fit({
    x: x.map((v) => [v]),
    y: [...y],
  })
  return { y: toFlat(fit.predict(GRID_ROWS)) }
}

/** A CART regression tree grown to the given depth with at least two points per leaf. */
function treeCurve(x: readonly number[], y: readonly number[], depth: number): Curve {
  const fit = decisionTreeRegressor({ maxDepth: depth, minSamplesLeaf: 2 }).fit({ x: x.map((v) => [v]), y: [...y] })
  return { y: toFlat(fit.predict(GRID_ROWS)) }
}

/**
 * Gaussian-process regression with kernel s·RBF(ℓ) + white noise σ², all three set by maximising the log marginal
 * likelihood on standardised targets (omai's `gpRegression`), its 95% predictive band for a new y and the fitted noise
 * standard deviation in the units of y.
 */
function gpCurve(x: readonly number[], y: readonly number[]): Curve {
  const kernel = sumKernel(scaleKernel(rbfKernel({ lengthScale: 0.2 }), 1), whiteNoiseKernel({ noiseLevel: 0.1 }))
  const fit = gpRegression.with({ kernel, alpha: 1e-8, normalizeY: true, bounds: [1e-3, 1e3] }).fit({
    x: x.map((v) => [v]),
    y: [...y],
  })
  const { mean, std } = fit.predictWithStd(GRID_ROWS)
  const m = toFlat(mean)
  const s = toFlat(std)
  const hyper = hyperparameters(fit.kernel)
  const valueOf = (suffix: string) => hyper.find((h) => h.name.endsWith(suffix))?.value[0] ?? NaN
  return {
    y: m,
    lower: m.map((v, k) => v - 1.96 * (s[k] ?? 0)),
    upper: m.map((v, k) => v + 1.96 * (s[k] ?? 0)),
    // The white-noise variance is fitted on targets divided by their standard deviation.
    noiseSd: Math.sqrt(valueOf('noiseLevel')) * fit.params.yStd,
  }
}

/** One family's fit on {@link GRID}. */
export function fitFamily(family: Family, x: readonly number[], y: readonly number[], knobs: FamilyKnobs): Curve {
  if (family === 'parametric') return polynomialCurve(x, y, knobs.degree)
  if (family === 'kernel') return kernelCurve(x, y, knobs.lengthScale)
  if (family === 'tree') return treeCurve(x, y, knobs.depth)
  return gpCurve(x, y)
}

/** The largest gap between two curves on {@link GRID} at points farther than `radius` from x0: how far a point's pull reaches. */
export function farShift(a: readonly number[], b: readonly number[], x0: number, radius = 0.25): number {
  let largest = 0
  GRID.forEach((v, k) => {
    if (Math.abs(v - x0) > radius) largest = Math.max(largest, Math.abs((a[k] ?? 0) - (b[k] ?? 0)))
  })
  return largest
}
