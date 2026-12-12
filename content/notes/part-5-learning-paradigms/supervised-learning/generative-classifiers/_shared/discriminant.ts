/**
 * The discriminant-analysis study of the LDA/QDA figure: two Gaussian classes with given means and covariances, a
 * seeded training sample, LDA and QDA fitted to it by omai's discriminant analysis, their posterior surfaces on a grid,
 * and test errors on fresh points against the Bayes rule of the true model.
 */
import { multivariateNormal } from 'omai-engine/dists'
import { discriminantAnalysis } from 'omai-engine/learn'
import { Generator } from 'omai-engine/random'
import { greater, toArray, toFlat } from 'omai-engine/tensor'

export type V = [number, number]
/** Symmetric 2×2 matrix stored as [s11, s12, s22]. */
export type S = [number, number, number]

export const covOf = (s1: number, s2: number, r: number): S => [s1 * s1, r * s1 * s2, s2 * s2]
const matrix = (c: S): number[][] => [
  [c[0], c[1]],
  [c[1], c[2]],
]

/** n draws of N(μ, Σ) as rows. */
function sampleClass(n: number, mu: V, c: S, g: Generator): V[] {
  const rows = toArray(multivariateNormal(mu, { covariance: matrix(c) }).sample(g.nextKey(), [n])) as number[][]
  return rows.map((r): V => [r[0], r[1]])
}

export interface DiscriminantStudy {
  readonly trainA: V[]
  readonly trainB: V[]
  /** P(class 1 | x) on the grid, rows along y. */
  readonly ldaZ: number[][]
  readonly qdaZ: number[][]
  readonly ldaErr: number
  readonly qdaErr: number
  readonly bayesErr: number
}

/**
 * Fit LDA (one pooled covariance) and QDA (one covariance per class), with unbiased covariances and the class
 * frequencies as priors (equal here), to n points per class; errors on nTest fresh points.
 */
export function discriminantStudy(
  n: number,
  mu: [V, V],
  cov: [S, S],
  grid: readonly number[],
  nTest: number,
): DiscriminantStudy {
  const g = new Generator(5)
  const trainA = sampleClass(n, mu[0], cov[0], g)
  const trainB = sampleClass(n, mu[1], cov[1], g)
  const h = new Generator(99)
  const testA = sampleClass(nTest / 2, mu[0], cov[0], h)
  const testB = sampleClass(nTest / 2, mu[1], cov[1], h)
  const train = { x: [...trainA, ...trainB], y: [...trainA.map(() => 0), ...trainB.map(() => 1)] }
  const test = [...testA, ...testB]
  const label = (i: number) => (i < testA.length ? 0 : 1)
  const rows = grid.flatMap((y) => grid.map((x) => [x, y]))
  const error = (predicted: ArrayLike<number>) =>
    Array.from(predicted).filter((p, i) => p !== label(i)).length / test.length
  const surface = (proba: number[][]) => grid.map((_, i) => grid.map((__, j) => proba[i * grid.length + j][1]))
  const fitted = (covariance: 'pooled' | 'class') => {
    const model = discriminantAnalysis({ covariance, unbiased: true }).fit(train)
    return {
      z: surface(toArray(model.predictProba(rows)) as number[][]),
      err: error(toFlat(model.predict(test))),
    }
  }
  const lda = fitted('pooled')
  const qda = fitted('class')
  // The Bayes rule of the true model with equal priors: class 1 where its log density is larger.
  const bayes = toFlat(
    greater(
      multivariateNormal(mu[1], { covariance: matrix(cov[1]) }).logProb(test),
      multivariateNormal(mu[0], { covariance: matrix(cov[0]) }).logProb(test),
    ),
  )
  return { trainA, trainB, ldaZ: lda.z, qdaZ: qda.z, ldaErr: lda.err, qdaErr: qda.err, bayesErr: error(bayes) }
}
