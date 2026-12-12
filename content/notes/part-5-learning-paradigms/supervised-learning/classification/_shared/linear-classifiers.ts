/**
 * Four linear classifiers on one two-class Gaussian problem, all from the engine: logistic regression (`linearModel`,
 * binomial), the linear support vector machine (`linearSvc`, hinge loss), linear discriminant analysis
 * (`linearDiscriminant`) and the perceptron (`perceptron`). The data come from `gaussianClasses`, whose truth gives
 * the Bayes boundary the fits are compared with, and the margin losses from `omai-engine/losses`.
 */
import { gaussianClasses } from 'omai-engine/datasets'
import { linearDiscriminant } from 'omai-engine/learn'
import { linearModel, perceptron } from 'omai-engine/linear'
import { hinge, logistic, mse, perceptron as perceptronLoss } from 'omai-engine/losses'
import { keyFromPath } from 'omai-engine/random'
import { linearSvc } from 'omai-engine/svm'
import { toArray, toFlat } from 'omai-engine/tensor'

export type Rows = number[][]
export type ModelName = 'logistic' | 'svm' | 'lda' | 'perceptron'
export type PerceptronVariant = 'plain' | 'averaged'

/** A boundary w₁x₁ + w₂x₂ + b = 0, oriented so that the score is positive on the class-1 side. */
export type Line = { w: [number, number]; b: number }

export const MODELS: { name: ModelName; label: string }[] = [
  { name: 'logistic', label: 'logistic regression' },
  { name: 'svm', label: 'linear SVM' },
  { name: 'lda', label: 'LDA' },
  { name: 'perceptron', label: 'perceptron' },
]

/** The class means before rescaling and the shared covariance of the two classes. */
export const MEANS = [
  [-1, 0],
  [1, 0],
]
export const COVARIANCE = [
  [1, 0.5],
  [0.5, 1],
]
/** Rows of the held-out sample the test errors are measured on. */
const TEST_ROWS = 20000

export type Problem = {
  x: Rows
  y: number[]
  /** The Bayes boundary of the generating model. */
  bayes: Line
  /** The held-out sample, without any added points. */
  test: { x: Rows; y: number[] }
}

/**
 * Training and test data: two Gaussian classes with covariance COVARIANCE whose means are `separation` apart in
 * Mahalanobis distance, a share `prevalence` of class 1, and the Bayes boundary of that model.
 */
export function makeProblem(seed: number, n: number, separation: number, prevalence: number): Problem {
  const options = { means: MEANS, covariances: [COVARIANCE, COVARIANCE], separation, prevalence }
  const train = gaussianClasses(keyFromPath(0, seed), { ...options, n })
  const test = gaussianClasses(keyFromPath(0, seed, 1), { ...options, n: TEST_ROWS })
  const extra = train.truth.extra as unknown as { means: Rows; priors: number[] }
  const [m0, m1] = extra.means
  // w = Σ⁻¹(μ₁ − μ₀), b = −½(μ₀ + μ₁)ᵀw + log(π₁/π₀) for the shared covariance [[1, ρ], [ρ, 1]].
  const rho = COVARIANCE[0][1]
  const d = [m1[0] - m0[0], m1[1] - m0[1]]
  const det = 1 - rho * rho
  const w: [number, number] = [(d[0] - rho * d[1]) / det, (d[1] - rho * d[0]) / det]
  const mid = [(m0[0] + m1[0]) / 2, (m0[1] + m1[1]) / 2]
  const b = -(w[0] * mid[0] + w[1] * mid[1]) + Math.log(extra.priors[1] / extra.priors[0])
  return {
    x: toArray(train.data.x) as Rows,
    y: toFlat(train.data.y),
    bayes: { w, b },
    test: { x: toArray(test.data.x) as Rows, y: toFlat(test.data.y) },
  }
}

/** The four boundaries fitted to rows `x` with labels `y` in {0, 1}. */
export function fitAll(x: Rows, y: number[], variant: PerceptronVariant, seed: number): Record<ModelName, Line> {
  // Logistic regression and the SVM share scikit-learn's default C = 1: ½|w|² + C Σ loss, so alpha = 1 / (n C).
  const lr = linearModel({ family: 'binomial', alpha: 1 / x.length }).fit({ x, y })
  const svm = linearSvc.with({ C: 1, loss: 'hinge', maxIter: 5000 }).fit({ x, y })
  const lda = linearDiscriminant().fit({ x, y })
  const pc = perceptron({ variant, maxEpochs: 20, shuffle: true }).fit({ x, y }, { key: keyFromPath(0, seed, 2) })
  // LDA keeps one discriminant per class; its two-class decision function is their difference, read off at three points.
  const [f00, f10, f01] = toFlat(
    lda.decisionFunction([
      [0, 0],
      [1, 0],
      [0, 1],
    ]),
  )
  return {
    logistic: { w: [lr.params.coef[0], lr.params.coef[1]], b: lr.params.intercept },
    svm: { w: [svm.params.coef[0][0], svm.params.coef[0][1]], b: svm.params.intercept[0] },
    lda: { w: [f10 - f00, f01 - f00], b: f00 },
    perceptron: { w: [pc.params.coef[0], pc.params.coef[1]], b: pc.params.intercept },
  }
}

/** The share of rows on the wrong side of a boundary (score ≥ 0 predicts class 1). */
export function errorRate(line: Line, x: Rows, y: number[]): number {
  let wrong = 0
  x.forEach(([a, c], i) => {
    const predicted = line.w[0] * a + line.w[1] * c + line.b >= 0 ? 1 : 0
    if (predicted !== y[i]) wrong++
  })
  return wrong / x.length
}

/** The angle in degrees between the normals of two boundaries, in [0, 180]. */
export function angleBetween(a: Line, b: Line): number {
  const dot = a.w[0] * b.w[0] + a.w[1] * b.w[1]
  const cos = dot / (Math.hypot(a.w[0], a.w[1]) * Math.hypot(b.w[0], b.w[1]))
  return (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI
}

/**
 * The losses of the four methods as functions of the margin m = t f(x), t ∈ {−1, +1}: the logistic loss, the hinge,
 * the perceptron loss and the squared loss (1 − m)², whose minimiser over linear scores has LDA's direction.
 */
export function marginLosses(m: number[]): Record<ModelName, number[]> {
  const ones = m.map(() => 1)
  const none = { reduction: 'none' as const }
  return {
    logistic: toFlat(logistic(m, ones, none)),
    svm: toFlat(hinge(m, ones, none)),
    lda: toFlat(mse(m, ones, none)),
    perceptron: toFlat(perceptronLoss(m, ones, none)),
  }
}
