/**
 * CAVI on a one-dimensional Bayesian Gaussian mixture with omai-engine's `variationalMixtureAlgorithm` (finite
 * Dirichlet prior on the weights, Normal-Wishart per component, scikit-learn's data-dependent priors), started by
 * assigning every point to the nearest of K random data points, with the predictive density of each step: a mixture of
 * Student t (Bishop, 2006, eq. 10.81).
 */
import { studentT } from 'omai-engine/dists'
import { expectedWeights, variationalMixtureAlgorithm, variationalPriors } from 'omai-engine/mixture'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The most points the figure asks for: n draws are the first n of these, so a larger n adds points. */
const MAX_POINTS = 1000

/** n draws from three Gaussians (means −3, 0.5, 4; sds 0.7, 0.5, 1), the i-th from component i mod 3. */
export function mixtureData(n: number): number[] {
  const g = new Generator(keyFromPath(0, 'mixture-data'))
  const z = toFlat(g.normal([Math.max(n, MAX_POINTS)]))
  const centres = [-3, 0.5, 4]
  const sds = [0.7, 0.5, 1]
  return Array.from({ length: n }, (_, i) => centres[i % 3] + sds[i % 3] * z[i])
}

export interface CaviStep {
  /** The lower bound (NaN before the first update). */
  readonly elbo: number
  readonly weights: number[]
  /** The predictive density on the grid, and each component's share of it. */
  readonly density: number[]
  readonly components: number[][]
}

export const ITERS = 80

/**
 * The steps of CAVI from a hard assignment to the nearest of K random data points, and how the run ended.
 *
 * @param data - The points.
 * @param k - Components.
 * @param alpha0 - The Dirichlet concentration of the weights.
 * @param grid - Where the predictive density is evaluated.
 */
export function caviMixture(data: number[], k: number, alpha0: number, grid: number[]) {
  const x = data.map((v) => [v])
  const u = toFlat(new Generator(keyFromPath(0, 'cavi-init')).uniform([data.length], 0, 1))
  const centres = data
    .map((_, i) => i)
    .sort((a, b) => u[a] - u[b])
    .slice(0, k)
    .map((i) => data[i])
  const start = data.map((v) => {
    let best = 0
    centres.forEach((c, j) => {
      if (Math.abs(v - c) < Math.abs(v - centres[best])) best = j
    })
    return centres.map((_, j) => (j === best ? 1 : 0))
  })
  const priors = variationalPriors(x, k, { weightConcentration: alpha0 })
  const alg = variationalMixtureAlgorithm(x, start, priors, { weightPrior: 'dirichlet_distribution', tol: 1e-8 })
  const steps: CaviStep[] = []
  let status = 'completed'
  for (const { state, status: s } of iterate(alg, { maxSteps: ITERS, seed: 0 })) {
    const post = state.posterior
    const weights = expectedWeights(post)
    // Bishop eq. 10.81 in one dimension: Student t with ν_k degrees of freedom, location m_k and squared scale
    // (1 + β_k) Σ_k / β_k, where Σ_k (scikit-learn's covariance) is the Wishart's inverse scale over ν_k.
    const components = weights.map((w, j) => {
      const df = post.degreesOfFreedom[j]
      const beta = post.meanPrecision[j]
      const scale = Math.sqrt(((1 + beta) * post.covariances[j][0][0]) / beta)
      const pdf = toFlat(studentT(df, post.means[j][0], scale).prob(grid))
      return Array.from(pdf, (p) => w * p)
    })
    const density = grid.map((_, i) => components.reduce((a, c) => a + c[i], 0))
    steps.push({ elbo: state.lowerBound > -1e300 ? state.lowerBound : Number.NaN, weights, density, components })
    if (s) status = s
  }
  return { steps, status }
}
