/**
 * The prior-data fitted network figure of the tabular-foundation-models note, on omai: synthetic datasets drawn from a
 * Gaussian-process prior (`multivariateNormal` over an omai kernel's Gram matrix), the exact posterior predictive
 * distribution under that prior (omai's `gpRegression` with the kernel held fixed), which a network trained on the
 * prior's datasets learns to approximate, and a boosted-tree fit of the same points (omai's gradient boosting) beside it.
 */
import { multivariateNormal } from 'omai-engine/dists'
import { gradientBoostingRegressor } from 'omai-engine/ensembles'
import { gpRegression } from 'omai-engine/gp'
import { rbfKernel, scaleKernel } from 'omai-engine/kernels'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

export const PFN_RANGE: [number, number] = [-3, 3]
export const PFN_GRID = Array.from({ length: 121 }, (_, i) => PFN_RANGE[0] + ((PFN_RANGE[1] - PFN_RANGE[0]) * i) / 120)

/** The prior over datasets: f ~ GP(0, k) with a unit-variance squared-exponential kernel, y = f(x) + N(0, noise²). */
export type PfnPrior = { lengthScale: number; noise: number }

const priorKernel = (prior: PfnPrior) => scaleKernel(rbfKernel({ lengthScale: prior.lengthScale }), 1)

/**
 * Synthetic datasets from the prior: `count` functions drawn on the grid, and for each, `size` points at random grid
 * inputs with noise added. A network trained on many such datasets, each split into context and query points, learns
 * the posterior predictive distribution of the prior.
 */
export function priorDatasets(
  prior: PfnPrior,
  count: number,
  size: number,
  seed: number,
): { curves: number[][]; x: number[][]; y: number[][] } {
  const gram = toArray(priorKernel(prior).k(PFN_GRID.map((v) => [v]))) as number[][]
  const covariance = gram.map((row, i) => row.map((v, j) => v + (i === j ? 1e-6 : 0)))
  const curves = toArray(
    multivariateNormal(
      PFN_GRID.map(() => 0),
      { covariance },
    ).sample(keyFromPath(seed, 80), [count]),
  ) as number[][]
  const g = new Generator(keyFromPath(seed, 81))
  const where = toFlat(g.uniform([count, size]))
  const noise = toFlat(g.normal([count, size]))
  const x: number[][] = []
  const y: number[][] = []
  curves.forEach((curve, c) => {
    const idx = Array.from({ length: size }, (_, k) => Math.floor(where[c * size + k] * PFN_GRID.length))
    x.push(idx.map((i) => PFN_GRID[i]))
    y.push(idx.map((i, k) => curve[i] + prior.noise * noise[c * size + k]))
  })
  return { curves, x, y }
}

/**
 * The posterior predictive distribution of y at every grid input given the context points, under the prior: omai's
 * Gaussian-process regression with the prior's kernel held fixed (no hyperparameter fit), its function variance plus
 * the noise variance. Returns the mean and the central 90% interval.
 */
export function posteriorPredictive(
  points: readonly (readonly [number, number])[],
  prior: PfnPrior,
): { mean: number[]; lower: number[]; upper: number[] } {
  if (points.length === 0) {
    const sd = Math.sqrt(1 + prior.noise ** 2)
    return {
      mean: PFN_GRID.map(() => 0),
      lower: PFN_GRID.map(() => -1.645 * sd),
      upper: PFN_GRID.map(() => 1.645 * sd),
    }
  }
  const fitted = gpRegression
    .with({ kernel: priorKernel(prior), alpha: prior.noise ** 2, optimise: false })
    .fit({ x: points.map((p) => [p[0]]), y: points.map((p) => p[1]) })
  const out = fitted.predictWithStd(PFN_GRID.map((v) => [v]))
  const mean = Array.from(toFlat(out.mean))
  const sd = Array.from(toFlat(out.std), (s) => Math.sqrt(s * s + prior.noise ** 2))
  return { mean, lower: mean.map((m, i) => m - 1.645 * sd[i]), upper: mean.map((m, i) => m + 1.645 * sd[i]) }
}

/** omai's gradient boosting (100 depth-2 trees, learning rate 0.1, leaves of one point allowed) on the context points. */
export function boostedFit(points: readonly (readonly [number, number])[], seed: number): number[] {
  if (points.length < 2) return PFN_GRID.map(() => (points[0] ? points[0][1] : 0))
  const model = gradientBoostingRegressor({ nEstimators: 100, learningRate: 0.1, maxDepth: 2, minSamplesLeaf: 1 }).fit(
    { x: points.map((p) => [p[0]]), y: points.map((p) => p[1]) },
    { key: keyFromPath(seed, 82) },
  )
  return Array.from(toFlat(model.predict(PFN_GRID.map((v) => [v]))))
}
