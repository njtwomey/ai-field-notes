/**
 * Relevance vector machine regression of noisy sin x / x, for relevance-vector-machine (RvmFit.tsx). The model is
 * omai-engine's `relevanceVectorMachine` over a squared-exponential kernel basis; this module only draws the data and
 * reads the fit and its pruning trace into plain arrays.
 */
import { relevanceVectorMachine } from 'omai-engine/gp'
import { rbfKernel } from 'omai-engine/kernels'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { metricSeries } from 'omai-engine/trace'

export const sinc = (x: number) => (x === 0 ? 1 : Math.sin(x) / x)

/** N inputs uniform on [-10, 10], sorted, with targets sin x / x plus Gaussian noise of standard deviation `noise`. */
export function sincSample(n: number, noise: number, seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  const x = Array.from({ length: n }, () => -10 + 20 * item(g.uniform([]))).sort((a, b) => a - b)
  return { x, y: x.map((v) => sinc(v) + noise * item(g.normal([]))) }
}

/**
 * Tipping's setting: flat hyperpriors on the precisions (the engine's defaults are scikit-learn's Gamma(1e-6, 1e-6),
 * which hold an unneeded precision at a finite value near 1e3 instead of letting it diverge), a basis function pruned
 * once its prior variance falls below 1e-6, and updates run until the weights move by less than 1e-6.
 */
const rvm = relevanceVectorMachine.with({
  threshold: 1e6,
  tol: 1e-6,
  maxIter: 2000,
  alpha1: 0,
  alpha2: 0,
  lambda1: 0,
  lambda2: 0,
})

export type SincRvm = {
  /** Predictive mean and standard deviation (noise included) on `grid`. */
  mean: number[]
  sd: number[]
  /** Indices of the training inputs kept as relevance vectors. */
  relevant: number[]
  /** The estimated noise standard deviation 1/√β. */
  noiseSd: number
  /** Relevance vectors left after each evidence update. */
  trace: { steps: number[]; relevant: number[] }
}

/** Fit the relevance vector machine with Gaussian bumps of length scale `width` and predict on `grid`. */
export function fitSincRvm(x: number[], y: number[], width: number, grid: readonly number[]): SincRvm {
  const fitted = rvm.with({ kernel: rbfKernel({ lengthScale: width }) }).fit({ x: x.map((v) => [v]), y })
  const p = fitted.predictWithStd(grid.map((v) => [v]))
  const left = metricSeries(fitted.run, 'solver/relevant')
  return {
    mean: toFlat(p.mean),
    sd: toFlat(p.std),
    relevant: fitted.params.relevant,
    noiseSd: 1 / Math.sqrt(fitted.params.noise),
    trace: { steps: left.steps, relevant: left.values },
  }
}
