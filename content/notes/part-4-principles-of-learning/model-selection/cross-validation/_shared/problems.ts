/**
 * Shared problems and learners for the cross-validation figures. Everything here composes engine calls: the data come
 * from seeded engine draws, the learners are engine estimators or thin wrappers that hand a P-spline fit to
 * `crossValidate`, and the metrics are engine metrics.
 *
 * The P-spline smoother is composed from omai pieces: the cubic B-spline basis and second-difference penalty of
 * `ps` on the fixed range [-1, 1], and the penalised normal equations solved with `solve`. It equals aifn's
 * `pspline` with `range: [-1, 1]` to rounding.
 */
import { defineEstimator, pipeline, requireVerb, rowsOf, type LearnData } from 'omai-engine/learn'
import { polynomialFeatures } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { meanSquaredError } from 'omai-engine/metrics'
import { gaussianClasses } from 'omai-engine/datasets'
import { Generator, keyFromPath } from 'omai-engine/random'
import { solve } from 'omai-engine/numerics/linalg'
import { ps } from 'omai-engine/stats/smoothing'
import {
  add,
  asTensor,
  fromStorage,
  matmul,
  mul,
  sin,
  toArray,
  toFlat,
  transpose,
  type Tensor,
  type TensorLike,
} from 'omai-engine/tensor'

/** The regression function of every regression figure: $f(x) = \sin(\pi x)$ on $[-1, 1]$. */
export const truth = (x: number) => Math.sin(Math.PI * x)

/** A seed path for `keyFromPath`: strings and non-negative integers. */
export type SeedPath = readonly (string | number)[]

/** A regression sample: the inputs and targets as plain arrays, and as data an omai estimator fits (`x` is $n \times 1$). */
export interface SineSample {
  readonly x: Float64Array
  readonly y: Float64Array
  readonly data: { readonly x: Tensor; readonly y: Tensor }
}

/**
 * $n$ points with $x$ uniform on $[-1, 1]$ and $y = \sin(\pi x) + \sigma\varepsilon$, $\varepsilon \sim N(0, 1)$, drawn
 * from the keys `[...path, 'x']` and `[...path, 'noise']`.
 */
export function sineSample(path: SeedPath, n: number, noise: number): SineSample {
  const xt = new Generator(keyFromPath(0, ...path, 'x')).uniform([n], -1, 1)
  const eps = new Generator(keyFromPath(0, ...path, 'noise')).normal([n])
  const x = Float64Array.from(xt.data)
  const y = Float64Array.from(toFlat(add(sin(mul(xt, Math.PI)), mul(eps, noise))))
  return {
    x,
    y,
    data: { x: fromStorage(x, [n, 1], 'float64'), y: fromStorage(y, [n], 'float64') },
  }
}

/**
 * A large fresh sample from the same generator: the test error of a fitted model on it stands in for the model's true
 * prediction error.
 */
export function freshSineSample(path: SeedPath, noise: number, n = 2000): SineSample {
  return sineSample([...path, 'fresh'], n, noise)
}

/** The hyperparameters of `ridgePolynomial`. */
interface RidgePolynomialHyper {
  readonly degree: number
  readonly l2: number
}

const polynomialPipeline = (degree: number, alpha: number) =>
  pipeline([
    ['features', polynomialFeatures({ degree })],
    ['ridge', linearModel({ family: 'gaussian', alpha })],
  ])

/**
 * A polynomial of degree $d$ fitted by ridge regression with a small penalty `l2` (default 0.1) on the summed squared
 * error, which keeps fits to a handful of points stable. omai's `linearModel` scales its penalty per sample, so each
 * fit uses $\alpha = \ell_2 / n$ for the $n$ rows it is given: every fold of a cross-validation gets the same summed
 * penalty, as scikit-learn's `Ridge(alpha=l2)`.
 */
export function ridgePolynomial(degree: number, l2 = 0.1) {
  return defineEstimator(
    {
      name: 'ridge-polynomial',
      kind: 'regressor',
      fit: (data: LearnData, h: RidgePolynomialHyper, options) =>
        polynomialPipeline(h.degree, h.l2 / rowsOf(data.x)).fit(data, { ...options, explain: false }).params,
      methods: (params, h: RidgePolynomialHyper) => {
        const predict = requireVerb(polynomialPipeline(h.degree, h.l2).revive(params), 'predict', 'ridgePolynomial')
        return { predict, nFeaturesIn: 1 }
      },
    },
    { degree, l2 },
  )
}

/** The hyperparameters of `psplineEstimator`. */
interface PsplineHyper {
  readonly lambda: number
  readonly segments: number
}

const flat = (t: TensorLike) => Float64Array.from(toFlat(asTensor(t)))

/** A P-spline fit as plain numbers: its smoother matrix, leverages, degrees of freedom and predictions. */
export interface PsplineFit {
  /** The fitted values at the training inputs. */
  readonly fitted: Float64Array
  /** The smoother (hat) matrix S, row-major n x n: the fitted values are S y. */
  readonly hat: Float64Array
  /** The leverages S_ii. */
  readonly leverage: Float64Array
  /** The effective degrees of freedom, tr S. */
  readonly edf: number
  /** The generalised cross-validation score n RSS / (n - tr S)^2. */
  readonly gcv: number
  readonly predict: (x: ArrayLike<number>) => Float64Array
}

/**
 * The P-spline smoother fitted to plain arrays: cubic B-splines on `segments` equal intervals of the fixed range
 * $[-1, 1]$ with a second-difference penalty `lambda` on neighbouring coefficients. The coefficients solve
 * $(B^\top B + \lambda D^\top D)\beta = B^\top y$; the smoother matrix is $S = B (B^\top B + \lambda D^\top D)^{-1} B^\top$.
 */
export function psplineFit(x: ArrayLike<number>, y: ArrayLike<number>, lambda: number, segments = 15): PsplineFit {
  const n = x.length
  const { design, gramPenalised, beta, predict } = psplineCoefficients(x, y, lambda, segments)
  const hat = Float64Array.from(toFlat(matmul(design, solve(gramPenalised, transpose(design)))))
  const fitted = Float64Array.from(toFlat(matmul(design, beta)))
  const leverage = Float64Array.from({ length: n }, (_, i) => hat[i * n + i])
  const edf = leverage.reduce((a, v) => a + v, 0)
  const rss = fitted.reduce((a, f, i) => a + (y[i] - f) ** 2, 0)
  return {
    fitted,
    hat,
    leverage,
    edf,
    gcv: (n * rss) / (n - edf) ** 2,
    predict,
  }
}

/** The penalised least-squares fit of `psplineFit` without the smoother matrix: what a refit inside a CV needs. */
function psplineCoefficients(x: ArrayLike<number>, y: ArrayLike<number>, lambda: number, segments: number) {
  const basis = ps(Array.from(x), { k: segments + 3, degree: 3, order: 2, range: [-1, 1] })
  const design = basis.X
  const penalty = basis.penalties[0]
  if (!penalty) throw new Error('psplineFit: the basis has no penalty')
  const gramPenalised = add(matmul(transpose(design), design), mul(penalty, lambda))
  const beta = solve(gramPenalised, matmul(transpose(design), asTensor(Array.from(y))))
  const predict = (at: ArrayLike<number>) => Float64Array.from(toFlat(matmul(basis.evaluate(Array.from(at)), beta)))
  return { design, gramPenalised, beta, predict }
}

/**
 * The P-spline smoother of `psplineFit` as an omai estimator, so that omai's splitters, searches and
 * `crossValPredict` can refit it. The training rows are kept as plain arrays, and predictions come back as an omai
 * tensor.
 */
export function psplineEstimator(lambda: number, segments = 15) {
  return defineEstimator(
    {
      name: 'p-spline',
      kind: 'regressor',
      fit: (data: LearnData) => ({ x: Array.from(flat(data.x)), y: Array.from(flat(data.y ?? [])) }),
      methods: (p: { x: number[]; y: number[] }, h: PsplineHyper) => {
        const fit = psplineCoefficients(p.x, p.y, h.lambda, h.segments)
        return {
          predict: (x: TensorLike) => {
            const q = flat(x)
            return fromStorage(fit.predict(q), [q.length], 'float64')
          },
          nFeaturesIn: 1,
        }
      },
    },
    { lambda, segments },
  )
}

/** The test mean squared error of a fitted model on a sample. */
export function testMse(model: { predict?: (x: TensorLike) => Tensor }, sample: SineSample) {
  if (!model.predict) throw new Error('testMse: the model does not predict')
  return meanSquaredError(sample.data.y, model.predict(sample.data.x)).estimate.value
}

/** Two Gaussian classes as plain rows: the inputs, the labels and the Bayes error of the population. */
export interface TwoClasses {
  readonly x: number[][]
  readonly y: number[]
  readonly bayes: number
}

/**
 * n points from two Gaussian classes with identity covariance in two dimensions, the means at (∓separation/2, 0), so
 * the Mahalanobis distance between them is `separation` (omai's `gaussianClasses`, drawn from the key `path`). Class
 * 1 makes up the share `prevalence` (default one half); the rows come class 0 first. The Bayes error is exact.
 */
export function twoGaussians(path: SeedPath, n: number, separation: number, prevalence = 0.5): TwoClasses {
  const { data, truth } = gaussianClasses(keyFromPath(0, ...path), {
    means: [
      [-1, 0],
      [1, 0],
    ],
    separation,
    n,
    prevalence,
    shuffle: false,
  })
  return {
    x: toArray(data.x) as number[][],
    y: Array.from(toFlat(data.y)),
    bayes: truth.bayesError ?? NaN,
  }
}
