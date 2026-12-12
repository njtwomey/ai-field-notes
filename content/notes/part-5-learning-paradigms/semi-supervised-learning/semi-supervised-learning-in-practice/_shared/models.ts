/**
 * Shared figure helper for the semi-supervised-in-practice notes: a nonlinear probabilistic classifier composed from
 * engine parts (random Fourier features of an RBF kernel, then an L2-penalised binomial linear model), as an engine
 * estimator, so that engine meta-learners such as `selfTrainingAlgorithm` can use it as their base.
 */
import { randomFourierFeatures, rbfKernel } from 'omai-engine/kernels'
import { defineEstimator, type Estimator } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { expit } from 'omai-engine/numerics/special'
import { keyFromPath } from 'omai-engine/random'
import { add, matmul, reshape, tensor, toFlat, type TensorLike } from 'omai-engine/tensor'

/** Options of `randomFeatureLogistic`. */
export interface RandomFeatureLogisticOptions {
  /** Number D of random Fourier features. */
  readonly components: number
  /** Lengthscale of the squared-exponential kernel the features approximate. */
  readonly lengthscale: number
  /** L2 penalty on the logistic weights, on the summed log loss (so it does not shrink as the data grow). */
  readonly l2: number
  /** Seed of the feature draw, fixed so that every fit of the estimator uses the same features. */
  readonly seed: number
  /** Input dimension (default 2). */
  readonly dim?: number
}

/** The fitted logistic weights on the features: plain JSON, so the engine can revive the estimator. */
type Params = { readonly coef: number[]; readonly intercept: number }

/**
 * A logistic regression on D fixed random Fourier features of the input: a smooth nonlinear classifier, in effect a
 * one-hidden-layer network whose first layer is frozen at random weights. Classes are 0 and 1; `predictProba` gives
 * `[m, 2]` probabilities.
 */
export function randomFeatureLogistic(options: RandomFeatureLogisticOptions): Estimator {
  const features = randomFourierFeatures({
    inputDim: options.dim ?? 2,
    nComponents: options.components,
    kernel: rbfKernel({ lengthScale: options.lengthscale }),
    key: keyFromPath(0, 'random-feature-logistic', options.seed),
  })
  const positive = (x: TensorLike, p: Params) =>
    expit(add(matmul(features.transform(x), reshape(tensor(p.coef), [-1, 1])), p.intercept))
  return defineEstimator(
    {
      name: 'random-feature-logistic',
      kind: 'classifier',
      fit: (data): Params => {
        const z = features.transform(data.x)
        const n = z.shape[0] ?? 1
        // An L2 penalty λ on the summed log loss is alpha = λ / n on the mean.
        const fit = linearModel({ family: 'binomial', alpha: options.l2 / n }).fit({ x: z, y: data.y })
        return { coef: [...fit.params.coef], intercept: fit.params.intercept }
      },
      methods: (p: Params) => ({
        classes: [0, 1],
        predictProba: (x: TensorLike) => tensor(toFlat(positive(x, p)).map((v) => [1 - v, v])),
        predict: (x: TensorLike) => tensor(toFlat(positive(x, p)).map((v) => (v > 0.5 ? 1 : 0))),
      }),
    },
    { ...options },
  )
}
