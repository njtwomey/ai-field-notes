/**
 * The study of test error against dimension for Gaussian discriminant analysis: two Gaussian classes in d dimensions
 * whose means differ in the first two coordinates, with an AR(1) covariance (correlation 0.5 between neighbours), and
 * optionally a different covariance for class 1 in its first two coordinates. For each d, a few seeded training sets
 * of n points per class; LDA and QDA from omai's discriminant analysis, each plain and with Ledoit-Wolf shrinkage; the
 * error on fresh points and the Bayes error of the true model.
 */
import { gaussianClasses } from 'omai-engine/datasets'
import { discriminantAnalysis } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

export interface DimensionInput {
  readonly n: number
  readonly shared: boolean
  readonly dims: readonly number[]
  readonly reps: number
  readonly nTest: number
}

export interface DimensionResult {
  readonly dims: number[]
  readonly lda: number[]
  readonly ldaShrunk: number[]
  readonly qda: number[]
  readonly qdaShrunk: number[]
  readonly bayes: number[]
}

const ar1 = (d: number) =>
  Array.from({ length: d }, (_, i) => Array.from({ length: d }, (__, j) => 0.5 ** Math.abs(i - j)))

/** Class 1's covariance when the classes differ: variance 4 and correlation -0.25 in the first two coordinates. */
const changed = (d: number) => ar1(d).map((row, i) => row.map((v, j) => (i < 2 && j < 2 ? (i === j ? 4 : -1) : v)))

export function dimensionStudy(input: DimensionInput, progress: (fraction: number) => void): DimensionResult {
  const out: DimensionResult = { dims: [...input.dims], lda: [], ldaShrunk: [], qda: [], qdaShrunk: [], bayes: [] }
  const models = {
    lda: discriminantAnalysis({ covariance: 'pooled' }),
    ldaShrunk: discriminantAnalysis({ covariance: 'pooled', shrinkage: 'auto' }),
    qda: discriminantAnalysis({ covariance: 'class' }),
    qdaShrunk: discriminantAnalysis({ covariance: 'class', shrinkage: 'auto' }),
  }
  const names = ['lda', 'ldaShrunk', 'qda', 'qdaShrunk'] as const
  input.dims.forEach((d, di) => {
    const means = [new Array<number>(d).fill(0), Array.from({ length: d }, (_, i) => (i < 2 ? 1.2 : 0))]
    // A shared covariance passed once, [d, d], gets the exact Bayes error; a [2, d, d] pair gets a Monte Carlo one.
    const covariances = input.shared ? ar1(d) : [ar1(d), changed(d)]
    const sums = { lda: 0, ldaShrunk: 0, qda: 0, qdaShrunk: 0 }
    let bayes = 0
    for (let r = 0; r < input.reps; r++) {
      const train = gaussianClasses(keyFromPath(31, d, r, 0), { means, covariances, n: [input.n, input.n] })
      const test = gaussianClasses(keyFromPath(31, d, r, 1), { means, covariances, n: [input.nTest, input.nTest] })
      const data = { x: toArray(train.data.x) as number[][], y: Array.from(toFlat(train.data.y)) }
      const xt = toArray(test.data.x) as number[][]
      const yt = toFlat(test.data.y)
      for (const name of names) {
        const p = toFlat(models[name].fit(data).predict(xt))
        let wrong = 0
        for (let i = 0; i < yt.length; i++) if (p[i] !== yt[i]) wrong++
        sums[name] += wrong / yt.length / input.reps
      }
      // The Bayes error belongs to the model, not the sample: read it (computed on first read) once per dimension.
      if (r === 0) bayes = test.truth.bayesError ?? 0
      progress((di * input.reps + r + 1) / (input.dims.length * input.reps))
    }
    for (const name of names) out[name].push(sums[name])
    out.bayes.push(bayes)
  })
  return out
}
