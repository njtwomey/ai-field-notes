import { contaminationThreshold, flagOutliers } from 'omai-engine/anomaly'
import { makeBlobs } from 'omai-engine/datasets'
import { multivariateNormal, normal } from 'omai-engine/dists'
import { gaussianMixture } from 'omai-engine/mixture'
import { keyFromPath } from 'omai-engine/random'
import { gaussianKde, rankdata } from 'omai-engine/stats'
import { item, linspace, toFlat } from 'omai-engine/tensor'

export type Pt = [number, number]
export type DensityKind = 'mixture' | 'kde'

/** Three Gaussian clusters at the corners of a triangle; 240 normal points. */
export const CLUSTER_CENTRES: Pt[] = [
  [0, 0],
  [5, 0],
  [2.5, 4.3],
]

/**
 * Eight planted anomalies. The first sits in the empty middle of the triangle, close to the mean of all the data; the
 * others sit outside the clusters.
 */
export const PLANTED: Pt[] = [
  [2.5, 1.45],
  [-2.2, 3],
  [7.5, 3],
  [2.5, -2.4],
  [-2.4, -1.8],
  [7.6, -1.8],
  [5.2, 5.6],
  [-0.2, 5],
]

/** The 240 normal points: omai's makeBlobs with 100, 80 and 60 points and spreads 0.5, 0.7 and 0.6. */
export function clusterData(seed = 0): Pt[] {
  const { data } = makeBlobs(keyFromPath(seed, 1), {
    centers: CLUSTER_CENTRES,
    counts: [100, 80, 60],
    sd: [0.5, 0.7, 0.6],
    shuffle: false,
  })
  const flat = toFlat(data.x)
  return Array.from({ length: flat.length / 2 }, (_, i): Pt => [flat[2 * i], flat[2 * i + 1]])
}

export type DensityFit = {
  /** Negative log density of each training row (normal rows first, then the planted ones). */
  nll: number[]
  /** The threshold on the negative log density that flags the contamination fraction of the training rows. */
  tau: number
  flagged: boolean[]
  /** Negative log density on the grid, rows bottom-up (`heatmap` order). */
  grid: number[][]
}

export const GRID_X = toFlat(linspace(-3.5, 8.5, 61))
export const GRID_Y = toFlat(linspace(-3.5, 6.5, 51))
const GRID_POINTS: Pt[] = GRID_Y.flatMap((y) => GRID_X.map((x): Pt => [x, y]))

/**
 * Fit a density to all rows (normal and planted together, the unsupervised setting) and score by negative log density:
 * omai's gaussianMixture (EM, full covariances, three restarts) or gaussianKde (bandwidth factor times the data's
 * standard deviation). The kernel estimate scores training rows leave-one-out: each row's own kernel, the kernel's
 * density at its centre (omai multivariateNormal), is removed from the average. The threshold is omai's
 * contaminationThreshold on the training scores. Stands in for a density-model detector with leave-one-out kernel
 * scores, which omai-engine lacks (OMAI_ENGINE_GAPS.md, density-and-distance-methods-1).
 */
export function fitDensityScore(
  rows: Pt[],
  options: { kind: DensityKind; components: number; bandwidth: number; contamination: number },
): DensityFit {
  let logDensity: (x: Pt[]) => number[]
  let nll: number[]
  if (options.kind === 'mixture') {
    const model = gaussianMixture
      .with({ nComponents: options.components, nInit: 3 })
      .fit({ x: rows }, { key: keyFromPath(0, options.components) })
    logDensity = (x) => Array.from(toFlat(model.scoreSamples(x)))
    nll = logDensity(rows).map((v) => -v)
  } else {
    const kde = gaussianKde(rows, { bandwidth: options.bandwidth })
    logDensity = (x) => Array.from(toFlat(kde.logpdf(x)))
    const n = rows.length
    const own = Math.exp(item(multivariateNormal([0, 0], { covariance: kde.covariance }).logProb([0, 0])))
    nll = Array.from(toFlat(kde.evaluate(rows)), (p) => -Math.log(Math.max((n * p - own) / (n - 1), 1e-300)))
  }
  const tau = contaminationThreshold(nll, options.contamination)
  const flat = logDensity(GRID_POINTS)
  const grid = GRID_Y.map((_, i) => flat.slice(i * GRID_X.length, (i + 1) * GRID_X.length).map((v) => -v))
  return { nll, tau, flagged: flagOutliers(nll, tau), grid }
}

/** The rank of row i by decreasing score: 1 is the most anomalous, ties share the best rank (engine rankdata). */
export function rankOf(scores: number[], i: number): number {
  return toFlat(
    rankdata(
      scores.map((s) => -s),
      { method: 'min' },
    ),
  )[i]
}

/**
 * The typical-set study: n draws from a standard Gaussian in d dimensions (omai normal sampler) and the negative log
 * density of each under the true model, from omai's normal logProb summed over coordinates. Also the negative log
 * density of the mode (the origin), d/2 log 2π, and the mean and standard deviation of the score, d/2 log 2πe and
 * sqrt(d/2).
 */
export function typicalSetStudy(d: number, n: number, seed = 0) {
  const unit = normal(0, 1)
  const z = unit.sample(keyFromPath(seed, d), [n, d])
  const logp = toFlat(unit.logProb(z))
  const scores = Array.from({ length: n }, (_, i) => {
    let s = 0
    for (let j = 0; j < d; j++) s += logp[i * d + j]
    return -s
  })
  const modeScore = (d / 2) * Math.log(2 * Math.PI)
  return { scores, modeScore, mean: modeScore + d / 2, sd: Math.sqrt(d / 2) }
}
