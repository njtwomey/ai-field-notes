/**
 * The study of the comparing-density-estimators note: five density estimators, each tuned by a standard data-driven
 * rule, fitted to nested samples of growing size from a one-dimensional bimodal mixture or Haario's two-dimensional
 * banana, and scored by their mean log density on one held-out sample. Composed from engine calls: the histogram from
 * Freedman–Diaconis widths (`iqr`) and `histogram`/`histogram2d`, the kernel estimate from
 * `gaussianKde` (likelihood cross-validation; in two dimensions by the composed `kdeLikelihoodFactor`, which stands
 * in for a multivariate `'cv-likelihood'` option, OMAI_ENGINE_GAPS.md, density-estimation-2), the mixtures from
 * `gaussianMixture` with the component count chosen by BIC, and the nearest-neighbour estimate from `knnDensity`.
 */
import { gaussianMixture } from 'omai-engine/mixture'
import { keyFromPath } from 'omai-engine/random'
import { gaussianKde, histogram, histogram2d, iqr } from 'omai-engine/stats'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'
import { WINDOWS } from './bandwidth-matrix'
import { DOMAIN } from './bimodal'
import { knnDensity } from './knn'

export type ComparisonTarget = 'bimodal' | 'banana'

export const ESTIMATORS = ['histogram', 'kernel', 'nearest-neighbour', 'mixture', 'gaussian'] as const
export type Estimator = (typeof ESTIMATORS)[number]

/** The sample sizes of the study: nested prefixes of one sample per repeat. */
export const SIZES = [10, 20, 50, 100, 200, 500, 1000] as const

/** The held-out sample size. */
export const N_TEST = 2000

/**
 * The box each target's histogram covers and over which the nearest-neighbour estimate is normalised: wide enough to
 * hold every held-out point.
 */
export const BOXES: Record<ComparisonTarget, readonly (readonly [number, number])[]> = {
  bimodal: [[-5, 6]],
  banana: [
    [-6, 6],
    [-5, 22],
  ],
}

/** The window each target is drawn in. */
export const VIEWS: Record<ComparisonTarget, readonly (readonly [number, number])[]> = {
  bimodal: [DOMAIN],
  banana: [WINDOWS.banana.x, WINDOWS.banana.y],
}

type Rows = number[][]
type Density = (queries: Rows) => number[]

/** A fitted estimate: its density at any rows, and the tuning value its rule chose. */
export interface Fitted {
  readonly density: Density
  readonly tuning: number
}

const column = (rows: Rows, j: number) => rows.map((r) => r[j])

/**
 * A histogram with equal-width bins on each axis of the Freedman–Diaconis width 2 IQRⱼ n^(−1/(d+2)) (the exponent −1/3
 * in one dimension, −1/4 in two), laid from the box's lower corner and
 * mixed with weight 1/(n + 1) with the uniform density on the box, so that an empty bin scores a finite log density:
 * f̂ = (νₖ + v/V) / ((n + 1) v) for a bin of volume v holding νₖ points in a box of volume V. The tuning value is the
 * bin count.
 */
export function fitHistogram(train: Rows, box: readonly (readonly [number, number])[]): Fitted {
  const n = train.length
  const d = box.length
  const edges = box.map(([lo, hi], j) => {
    const h = 2 * iqr(column(train, j)) * n ** (-1 / (d + 2))
    const bins = Math.max(1, Math.ceil((hi - lo) / h))
    return Array.from({ length: bins + 1 }, (_, k) => lo + k * h)
  })
  const widths = edges.map((e) => e[1] - e[0])
  const cell = widths.reduce((a, b) => a * b, 1)
  const volume = edges.reduce((a, e) => a * (e[e.length - 1] - e[0]), 1)
  const counts: number[][] =
    d === 1
      ? [Array.from(toFlat(histogram(column(train, 0), { bins: edges[0] }).counts))]
      : (toArray(histogram2d(column(train, 0), column(train, 1), { bins: [edges[0], edges[1]] }).counts) as number[][])
  const index = (x: number, j: number) => {
    const k = Math.floor((x - edges[j][0]) / widths[j])
    return k >= 0 && k < edges[j].length - 1 ? k : -1
  }
  const density: Density = (queries) =>
    queries.map((q) => {
      const i = index(q[0], 0)
      const j = d === 1 ? 0 : index(q[1], 1)
      if (i < 0 || j < 0) return 0
      const nu = d === 1 ? counts[0][i] : counts[i][j]
      return (nu + cell / volume) / ((n + 1) * cell)
    })
  return { density, tuning: edges.reduce((a, e) => a * (e.length - 1), 1) }
}

/** The bandwidth factors the two-dimensional likelihood cross-validation searches. */
const FACTORS = Array.from(toFlat(linspace(Math.log(0.05), Math.log(1.5), 20))).map(Math.exp)

/**
 * The bandwidth factor of a Gaussian kernel estimate (kernel covariance factor² times the data covariance) that
 * maximises the leave-one-out log-likelihood Σᵢ log f̂₋ᵢ(xᵢ), searched on a log grid of factors. f̂₋ᵢ(xᵢ) comes from
 * the full estimate at xᵢ by removing the point's own kernel: (n f̂(xᵢ) − K(0)) / (n − 1). Stands in for a
 * multivariate `bandwidth: 'cv-likelihood'` in the engine's `gaussianKde`.
 */
export function kdeLikelihoodFactor(train: Rows): number {
  const n = train.length
  const d = train[0].length
  let best = FACTORS[0]
  let bestScore = -Infinity
  for (const f of FACTORS) {
    const fit = gaussianKde(train, { bandwidth: f })
    const C = toArray(fit.covariance) as number[][]
    const det = d === 1 ? C[0][0] : C[0][0] * C[1][1] - C[0][1] * C[1][0]
    const self = 1 / ((2 * Math.PI) ** (d / 2) * Math.sqrt(det))
    const full = toFlat(fit.evaluate(train))
    let score = 0
    for (let i = 0; i < n; i++) score += Math.log(Math.max((n * full[i] - self) / (n - 1), 1e-300))
    if (score > bestScore) {
      bestScore = score
      best = f
    }
  }
  return best
}

/**
 * A Gaussian kernel estimate with its bandwidth by likelihood cross-validation: the engine's `'cv-likelihood'` in one
 * dimension, `kdeLikelihoodFactor` in two. The tuning value is the factor on the data's standard deviation.
 */
export function fitKernel(train: Rows): Fitted {
  if (train[0].length === 1) {
    const fit = gaussianKde(column(train, 0), { bandwidth: 'cv-likelihood' })
    return { density: (q) => Array.from(toFlat(fit.evaluate(column(q, 0)))), tuning: fit.factor }
  }
  const fit = gaussianKde(train, { bandwidth: kdeLikelihoodFactor(train) })
  return { density: (q) => Array.from(toFlat(fit.evaluate(q))), tuning: fit.factor }
}

/**
 * The k-nearest-neighbour estimate with k = round(√n), divided by its integral over the box (by the midpoint rule on
 * `cells` cells per axis) so that it is a density there. The tuning value is k.
 */
export function fitNearestNeighbour(train: Rows, box: readonly (readonly [number, number])[], cells: number): Fitted {
  const k = Math.max(1, Math.round(Math.sqrt(train.length)))
  const mids = box.map(([lo, hi]) => Array.from({ length: cells }, (_, i) => lo + ((i + 0.5) * (hi - lo)) / cells))
  const nodes: Rows = box.length === 1 ? mids[0].map((x) => [x]) : mids[1].flatMap((y) => mids[0].map((x) => [x, y]))
  const cellVolume = box.reduce((a, [lo, hi]) => (a * (hi - lo)) / cells, 1)
  const mass = knnDensity(train, nodes, k).density.reduce((a, b) => a + b, 0) * cellVolume
  return { density: (q) => knnDensity(train, q, k).density.map((f) => f / mass), tuning: k }
}

/**
 * A Gaussian mixture by EM with full covariances, its component count chosen by BIC from 1 to `maxComponents`, at
 * most one component per 20 points.
 */
export function fitMixture(train: Rows, maxComponents: number, seed: number): Fitted {
  const top = Math.max(1, Math.min(maxComponents, Math.floor(train.length / 20)))
  const fits = Array.from({ length: top }, (_, i) =>
    gaussianMixture
      .with({ nComponents: i + 1, covarianceType: 'full', nInit: 2 })
      .fit({ x: train }, { key: keyFromPath(1, seed, i + 1), explain: false }),
  )
  const bics = fits.map((fit) => fit.bic(train))
  const best = bics.indexOf(Math.min(...bics))
  const fit = fits[best]
  return { density: (q) => Array.from(toFlat(fit.scoreSamples(q))).map(Math.exp), tuning: best + 1 }
}

/** The maximum-likelihood Gaussian: a one-component mixture. The tuning value is 1. */
export function fitGaussian(train: Rows, seed: number): Fitted {
  return fitMixture(train, 1, seed)
}
