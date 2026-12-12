/**
 * Two-dimensional Gaussian kernel density estimates with any bandwidth matrix H, f̂(x) = (1/n) Σ N(x; xᵢ, H), as the
 * engine's mixture of one batched multivariate normal, and the normal-reference bandwidth matrices of the scalar,
 * diagonal and full classes. `kdeWithMatrix` stands in for a bandwidth-matrix option of the engine's `gaussianKde`
 * (OMAI_ENGINE_GAPS.md, density-estimation-1).
 */
import { bananaDensity } from 'omai-engine/datasets'
import { multivariateNormal } from 'omai-engine/dists'
import { mixtureSameFamily } from 'omai-engine/dists/compose'
import { empiricalCovariance, scottFactor } from 'omai-engine/stats'
import { eigh } from 'omai-engine/numerics/linalg'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat, tensor } from 'omai-engine/tensor'

export type Matrix2 = [[number, number], [number, number]]
export type BandwidthClass = 'scalar' | 'diagonal' | 'full'

/** The density of the estimate with bandwidth matrix H at each query point. */
export function kdeWithMatrix(data: readonly number[][], H: Matrix2, queries: readonly number[][]): number[] {
  const n = data.length
  const estimate = mixtureSameFamily(
    { probs: Array.from({ length: n }, () => 1 / n) },
    multivariateNormal(
      data.map((r) => [...r]),
      { covariance: H },
    ),
  )
  return Array.from(toFlat(estimate.prob(queries.map((q) => [[...q]]))))
}

/** The sample covariance matrix (divisor n − 1) of two-column data. */
export function covariance2(data: readonly number[][]): Matrix2 {
  const n = data.length
  const c = toFlat(empiricalCovariance(data.map((r) => [...r]))).map((v) => (v * n) / (n - 1))
  return [
    [c[0], c[1]],
    [c[2], c[3]],
  ]
}

/**
 * The normal-reference bandwidth matrix of a class: f² Σ̂ for the full class, f² diag(Σ̂) for the diagonal class and
 * f² (tr Σ̂ / 2) I for the scalar class, with Scott's factor f = n^(−1/6) in two dimensions.
 */
export function referenceBandwidth(data: readonly number[][], kind: BandwidthClass): Matrix2 {
  const S = covariance2(data)
  const f2 = scottFactor(data.length, 2) ** 2
  if (kind === 'full') {
    return [
      [f2 * S[0][0], f2 * S[0][1]],
      [f2 * S[1][0], f2 * S[1][1]],
    ]
  }
  if (kind === 'diagonal') {
    return [
      [f2 * S[0][0], 0],
      [0, f2 * S[1][1]],
    ]
  }
  const s = (f2 * (S[0][0] + S[1][1])) / 2
  return [
    [s, 0],
    [0, s],
  ]
}

/**
 * Two conjugate semi-axes u₁, u₂ of the ellipse of H, with H = u₁u₁ᵀ + u₂u₂ᵀ: the eigenvectors scaled by the square
 * roots of their eigenvalues.
 */
export function axesOf(H: Matrix2): [[number, number], [number, number]] {
  const { eigenvalues, eigenvectors } = eigh(H)
  const values = toFlat(eigenvalues)
  const V = toArray(eigenvectors) as number[][]
  const axis = (j: number): [number, number] => {
    const s = Math.sqrt(Math.max(values[j], 0))
    return [s * V[0][j], s * V[1][j]]
  }
  return [axis(1), axis(0)]
}

/** The bandwidth matrix u₁u₁ᵀ + u₂u₂ᵀ whose ellipse has conjugate semi-axes u₁ and u₂. */
export function fromAxes(u1: readonly number[], u2: readonly number[]): Matrix2 {
  const off = u1[0] * u1[1] + u2[0] * u2[1]
  return [
    [u1[0] ** 2 + u2[0] ** 2, off],
    [off, u1[1] ** 2 + u2[1] ** 2],
  ]
}

export type Target = 'correlated' | 'banana'

const CORRELATED = multivariateNormal([0, 0], {
  covariance: [
    [1, 0.8],
    [0.8, 1],
  ],
})
const BANANA = bananaDensity({ a: 1.2, b: 0.6 })

/** The log density of a target at each row. */
export function targetLogDensity(target: Target, rows: readonly number[][]): number[] {
  const x = rows.map((r) => [...r])
  return Array.from(toFlat(target === 'correlated' ? CORRELATED.logProb(x) : BANANA.logProb(tensor(x))))
}

/** The plotting window of each target, square so that the axes have equal units. */
export const WINDOWS: Record<Target, { x: [number, number]; y: [number, number] }> = {
  correlated: { x: [-4, 4], y: [-4, 4] },
  banana: { x: [-5.5, 5.5], y: [-3.5, 7.5] },
}

/**
 * A training and a test sample from a two-dimensional target, with the true log density of the test points: a
 * Gaussian with correlation 0.8, or Haario's banana with x₀ ~ N(0, 1.2²) and x₁ | x₀ ~ N(0.6 (x₀² − 1.44), 1).
 */
export function targetSamples(target: Target, n: number, nTest: number, seed: number) {
  const draw = (part: number, count: number) =>
    target === 'correlated'
      ? (toArray(CORRELATED.sample(keyFromPath(0, seed, part), [count])) as number[][])
      : (toArray(BANANA.sample(keyFromPath(0, seed, part), count).x) as number[][])
  const train = draw(0, n)
  const test = draw(1, nTest)
  const logTrue = Array.from(toFlat(target === 'correlated' ? CORRELATED.logProb(test) : BANANA.logProb(tensor(test))))
  return { train, test, logTrue }
}
