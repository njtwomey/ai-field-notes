/**
 * Figure code for Bayesian and Dirichlet process mixtures, composed from omai-engine calls: blobs on a regular polygon
 * (`makeBlobs`), a variational Bayesian Gaussian mixture with a Dirichlet or Dirichlet-process prior on the weights
 * (`bayesianGaussianMixture`), and Chinese restaurant seatings (`chineseRestaurant`, `expectedTables`).
 */
import { makeBlobs } from 'omai-engine/datasets'
import { bayesianGaussianMixture, type WeightPrior } from 'omai-engine/mixture'
import { keyFromPath } from 'omai-engine/random'
import { chineseRestaurant, expectedTables } from 'omai-engine/stochastic'
import { item, toArray, toFlat } from 'omai-engine/tensor'

export type Vec2 = [number, number]

export const PRIOR_OPTIONS = [
  { value: 'dirichlet_process', label: 'Dirichlet process (stick-breaking)' },
  { value: 'dirichlet_distribution', label: 'finite Dirichlet' },
] as const satisfies readonly { value: WeightPrior; label: string }[]

/** `clusters` round blobs of `perCluster` points with unit spread, on a regular polygon with neighbours 4 apart. */
export function polygonBlobs(clusters: number, perCluster: number, seed: number): Vec2[] {
  const { data } = makeBlobs(keyFromPath(0, seed), {
    centers: clusters,
    layout: 'polygon',
    separation: 4,
    counts: Array.from({ length: clusters }, () => perCluster),
    sd: 1,
  })
  return (toArray(data.x) as number[][]).map((r): Vec2 => [r[0], r[1]])
}

/** A variational fit: expected weights, means, covariances, the expected points per component and each point's MAP component. */
export interface VariationalFit {
  readonly weights: number[]
  readonly means: Vec2[]
  readonly covariances: number[][][]
  /** Σᵢ rᵢₖ: the expected number of points in each component. */
  readonly occupancy: number[]
  readonly labels: number[]
}

/** The Bayesian Gaussian mixture with full covariances, from a k-means start. */
export function variationalFit(
  points: Vec2[],
  components: number,
  prior: WeightPrior,
  concentration: number,
  seed: number,
): VariationalFit {
  const model = bayesianGaussianMixture
    .with({
      nComponents: components,
      weightPrior: prior,
      weightConcentrationPrior: concentration,
      covarianceType: 'full',
      maxIter: 500,
      tol: 1e-4,
    })
    .fit({ x: points }, { key: keyFromPath(0, seed), explain: false })
  const resp = toArray(model.predictProba(points)) as number[][]
  return {
    weights: model.params.weights,
    means: model.params.means.map((m): Vec2 => [m[0], m[1]]),
    covariances: model.params.covariances,
    occupancy: Array.from({ length: components }, (_, k) => resp.reduce((s, r) => s + r[k], 0)),
    labels: Array.from(toFlat(model.predict(points)), Number),
  }
}

/** n customers seated by the Chinese restaurant process: each customer's table, numbered in order of opening. */
export function seating(alpha: number, n: number, seed: number): number[] {
  return Array.from(chineseRestaurant(keyFromPath(0, seed), alpha, n).tables)
}

/** The expected number of occupied tables after each of 1, …, n customers: Σ_{i<t} α/(α + i). */
export function expectedTableCurve(alpha: number, n: number): number[] {
  return Array.from({ length: n }, (_, t) => item(expectedTables(alpha, t + 1)))
}
