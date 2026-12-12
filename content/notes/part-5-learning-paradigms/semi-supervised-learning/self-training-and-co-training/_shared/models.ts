/**
 * Shared figure helpers for the self-training and co-training notes: probabilistic classifiers composed from engine
 * parts (random Fourier features, then L2-penalised logistic regression, or logistic regression alone) behind one
 * small learner interface, and a prediction grid.
 */
import { randomFourierFeatures, rbfKernel } from 'omai-engine/kernels'
import { linearModel } from 'omai-engine/linear'
import { foldIn, type Key, keyFromPath } from 'omai-engine/random'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'

/** A training set as plain rows and classes. */
export interface TrainingSet {
  readonly x: number[][]
  readonly y: number[]
}

/** A fitted classifier: class probabilities of rows, row-major n × K. */
export interface ClassModel {
  readonly proba: (x: number[][]) => Float64Array
}

/** A learner: fits a training set, drawing any randomness from `key`. */
export interface Learner {
  readonly fit: (data: TrainingSet, key: Key) => ClassModel
}

/**
 * L2-penalised logistic regression, ½ l2 ‖w‖² plus the summed log loss (omai's `alpha` is per row, so l2 / n); the
 * intercept is not penalised.
 */
export function logisticRegression(options: { l2: number }): Learner {
  return {
    fit: (data) => {
      const model = linearModel({ family: 'binomial', alpha: options.l2 / Math.max(1, data.y.length) }).fit(data)
      return {
        proba: (x) => (x.length === 0 ? new Float64Array(0) : Float64Array.from(toFlat(model.predictProba!(x)))),
      }
    },
  }
}

/** Options of `randomFeatureLogistic`. */
export interface RandomFeatureLogisticOptions {
  /** Number D of random Fourier features. */
  components: number
  /** Lengthscale of the squared-exponential kernel the features approximate. */
  lengthscale: number
  /** L2 penalty on the logistic weights. */
  l2: number
  /** Seed of the feature draw, fixed so that every fit of the learner uses the same features. */
  seed: number
  /** Input dimension (default 2). */
  dim?: number
  /** Noise applied to the training set in feature space before each fit (e.g. feature dropout). */
  featureNoise?: (data: TrainingSet, key: Key) => TrainingSet
}

/**
 * A logistic regression on D fixed random Fourier features of the input: a smooth nonlinear classifier, in effect a
 * one-hidden-layer network whose first layer is frozen at random weights.
 */
export function randomFeatureLogistic(options: RandomFeatureLogisticOptions): Learner {
  const features = randomFourierFeatures({
    inputDim: options.dim ?? 2,
    nComponents: options.components,
    kernel: rbfKernel({ lengthScale: options.lengthscale }),
    key: keyFromPath(0, options.seed, 'features'),
  })
  const transform = (x: number[][]): number[][] =>
    x.length === 0 ? [] : (toArray(features.transform(x)) as number[][])
  const logistic = logisticRegression({ l2: options.l2 })
  return {
    fit: (data, key) => {
      let z: TrainingSet = { x: transform(data.x), y: data.y }
      if (options.featureNoise) z = options.featureNoise(z, foldIn(key, 1))
      const model = logistic.fit(z, key)
      return { proba: (x) => model.proba(transform(x)) }
    },
  }
}

/** A rectangular grid of prediction points: the axis values and the points row by row (y outer, x inner). */
export function predictionGrid(
  xRange: readonly [number, number],
  yRange: readonly [number, number],
  nx: number,
  ny: number,
): { gx: number[]; gy: number[]; points: number[][] } {
  const gx = toFlat(linspace(xRange[0], xRange[1], nx))
  const gy = toFlat(linspace(yRange[0], yRange[1], ny))
  return { gx, gy, points: gy.flatMap((y) => gx.map((x) => [x, y])) }
}

/** P(class 1) − ½ on a grid from row-major two-class probabilities, as heatmap rows. */
export function centredField(probs: Float64Array, nx: number, ny: number): number[][] {
  return Array.from({ length: ny }, (_, r) => Array.from({ length: nx }, (_, c) => probs[2 * (r * nx + c) + 1] - 0.5))
}
