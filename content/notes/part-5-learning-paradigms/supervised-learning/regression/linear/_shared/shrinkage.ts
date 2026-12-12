/**
 * Posterior means for the normal-means problem y ~ N(θ, 1) under four sparse and non-sparse priors on θ, for the
 * sparse-Bayesian-priors figure, from omai's `normalMeansPosterior` (Gaussian and spike-and-slab in closed form, the
 * Laplace in normal CDFs, the horseshoe by quadrature over log λ), and the errors of each on one sparse problem.
 */
import { Generator, keyFromPath } from 'omai-engine/random'
import { jamesStein, normalMeansPosterior } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

/** The settings of the four priors. */
export interface PriorSettings {
  /** Gaussian prior standard deviation. */
  tau: number
  /** Laplace scale b. */
  laplace: number
  /** Horseshoe global scale. */
  horseshoe: number
  /** Spike-and-slab inclusion probability and slab standard deviation. */
  inclusion: number
  slab: number
}

/** The posterior means under each prior, one per observation, and the spike-and-slab inclusion probability. */
export interface PosteriorMeans {
  gaussian: number[]
  laplace: number[]
  horseshoe: number[]
  spikeSlab: number[]
  probability: number[]
}

/** The posterior mean of θ for each observation under the four priors of `settings`, with unit noise. */
export function posteriorMeans(y: readonly number[], settings: PriorSettings): PosteriorMeans {
  const mean = (prior: Parameters<typeof normalMeansPosterior>[1]) => toFlat(normalMeansPosterior([...y], prior).mean)
  const ss = normalMeansPosterior([...y], { kind: 'spikeSlab', inclusion: settings.inclusion, slab: settings.slab })
  return {
    gaussian: mean({ kind: 'gaussian', tau: settings.tau }),
    laplace: mean({ kind: 'laplace', scale: settings.laplace }),
    horseshoe: mean({ kind: 'horseshoe', tau: settings.horseshoe }),
    spikeSlab: toFlat(ss.mean),
    probability: ss.inclusion === undefined ? [] : toFlat(ss.inclusion),
  }
}

/** Total squared error of each estimator on one normal-means problem. */
export interface NormalMeansErrors {
  mle: number
  jamesStein: number
  gaussian: number
  laplace: number
  horseshoe: number
  spikeSlab: number
}

/**
 * A normal-means problem with `signals` means of size `size` among `total` (the rest zero), observed once each with
 * unit noise, and the total squared error of each estimator: the observations themselves, omai's positive-part
 * `jamesStein` (the Gaussian prior with its variance estimated), and the four posterior means.
 */
export function normalMeansErrors(
  settings: PriorSettings,
  size: number,
  signals = 10,
  total = 200,
  seed = 0,
): NormalMeansErrors {
  const theta = Array.from({ length: total }, (_, i) => (i < signals ? size : 0))
  const eps = toFlat(new Generator(keyFromPath(seed, 5)).normal([total]))
  const y = theta.map((t, i) => t + eps[i])
  const sse = (est: readonly number[]) => est.reduce((s, v, i) => s + (v - theta[i]) ** 2, 0)
  const means = posteriorMeans(y, settings)
  return {
    mle: sse(y),
    jamesStein: sse(toFlat(jamesStein(y).estimates)),
    gaussian: sse(means.gaussian),
    laplace: sse(means.laplace),
    horseshoe: sse(means.horseshoe),
    spikeSlab: sse(means.spikeSlab),
  }
}
