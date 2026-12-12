/**
 * One unlabelled sample summarised four ways for the unsupervised-learning overview: k-means centres (omai's
 * `kMeans`), a Gaussian kernel density estimate (`gaussianKde`), principal components (`pca`) and a Gaussian
 * mixture fitted by EM (`gaussianMixture`). Every fit is an omai-engine call; this module draws the sample, evaluates
 * the density on a grid and describes one query point in the terms of each summary.
 */
import { kMeans } from 'omai-engine/cluster'
import { makeBlobs } from 'omai-engine/datasets'
import { pca } from 'omai-engine/decomposition'
import { gaussianMixture } from 'omai-engine/mixture'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { keyFromPath } from 'omai-engine/random'
import { gaussianKde } from 'omai-engine/stats'
import { toArray, toFlat } from 'omai-engine/tensor'

/** The centres of the three groups the sample is drawn from. */
export const CENTRES = [
  [-3, -1],
  [0, 2],
  [3, -0.5],
] as const
/** The standard deviation of each group along each axis. */
export const SPREADS = [0.7, 1, 0.6] as const
/** The plotted box, the same on both axes. */
export const BOX: [number, number] = [-6, 6]
/** The density grid: 61 points per axis across {@link BOX}. */
export const GRID_AXIS = Array.from({ length: 61 }, (_, i) => BOX[0] + ((BOX[1] - BOX[0]) * i) / 60)

/** n points from omai's `makeBlobs`, split evenly between the three groups. */
export function sample(seed: number, n: number): number[][] {
  const g = makeBlobs(keyFromPath(seed, 0), { centers: CENTRES.map((c) => [...c]), n, sd: [...SPREADS] })
  return toArray(g.data.x) as number[][]
}

/** The settings of the four summaries. */
export interface SummaryKnobs {
  /** Clusters of k-means and components of the mixture. */
  readonly k: number
  /** The kernel density bandwidth factor: the kernel covariance is factor² times the sample covariance. */
  readonly bandwidth: number
  /** The seed of the k-means and mixture starts. */
  readonly seed: number
}

/** The four fitted summaries of one sample, with what the figure draws. */
export interface Summaries {
  readonly x: number[][]
  readonly kmeans: ReturnType<typeof fitKMeans>
  readonly kde: ReturnType<typeof gaussianKde>
  /** Log density on the grid, row r at y = GRID_AXIS[r] (row 0 at the bottom, as `heatmap` draws it). */
  readonly logDensityGrid: number[][]
  /** Log density of every sample point under the estimate, ascending. */
  readonly sampleLogDensity: number[]
  readonly pca: ReturnType<typeof fitPca>
  readonly mixture: ReturnType<typeof fitMixture>
  /** The 2-standard-deviation ellipse of each mixture component, as closed rings. */
  readonly ellipses: number[][][]
  /** The most responsible component of every sample point, numbered as {@link Summaries.componentOrder} says. */
  readonly mixtureLabels: number[]
  /**
   * componentOrder[j] is the k-means cluster whose centre is matched to mixture component j (greedily, nearest pair
   * first), so that a component and its cluster share a colour.
   */
  readonly componentOrder: number[]
}

const fitKMeans = (x: number[][], k: number, seed: number) =>
  kMeans.with({ nClusters: k, nInit: 4 }).fit({ x }, { key: keyFromPath(seed, 1) })
const fitPca = (x: number[][]) => pca.with({ nComponents: 2 }).fit({ x })
const fitMixture = (x: number[][], k: number, seed: number) =>
  gaussianMixture.with({ nComponents: k, covarianceType: 'full', nInit: 2 }).fit({ x }, { key: keyFromPath(seed, 2) })

/** Fit the four summaries to the rows of x. */
export function summarise(x: number[][], knobs: SummaryKnobs): Summaries {
  const kmeans = fitKMeans(x, knobs.k, knobs.seed)
  const kde = gaussianKde(x, { bandwidth: knobs.bandwidth })
  const grid = GRID_AXIS.flatMap((y) => GRID_AXIS.map((v) => [v, y]))
  const flat = toFlat(kde.logpdf(grid))
  const m = GRID_AXIS.length
  const logDensityGrid = GRID_AXIS.map((_, r) => flat.slice(r * m, (r + 1) * m))
  const sampleLogDensity = [...toFlat(kde.logpdf(x))].sort((a, b) => a - b)
  const mixture = fitMixture(x, knobs.k, knobs.seed)
  const ellipses = mixture.params.means.map(
    (mu, j) => toArray(covarianceEllipse(mu, mixture.params.covariances[j], { nStd: 2 }).points) as number[][],
  )
  const componentOrder = matchToCentres(mixture.params.means, kmeans.params.centres)
  const mixtureLabels = Array.from(toFlat(mixture.predict(x)), (j) => componentOrder[j] ?? j)
  return {
    x,
    kmeans,
    kde,
    logDensityGrid,
    sampleLogDensity,
    pca: fitPca(x),
    mixture,
    ellipses,
    mixtureLabels,
    componentOrder,
  }
}

/** Pair each mean with a distinct centre, closest pairs first; the index of the centre paired with each mean. */
function matchToCentres(means: readonly (readonly number[])[], centres: readonly (readonly number[])[]): number[] {
  const pairs = means.flatMap((m, j) =>
    centres.map((c, i) => ({ j, i, d: Math.hypot((m[0] ?? 0) - (c[0] ?? 0), (m[1] ?? 0) - (c[1] ?? 0)) })),
  )
  pairs.sort((a, b) => a.d - b.d)
  const order: number[] = means.map(() => -1)
  const taken = new Set<number>()
  for (const p of pairs) {
    if (order[p.j] !== -1 || taken.has(p.i)) continue
    order[p.j] = p.i
    taken.add(p.i)
  }
  return order
}

/** How each summary describes one point q. */
export interface PointReading {
  /** The k-means cluster of q (0-based) and its distance to that centre. */
  readonly cluster: number
  readonly centreDistance: number
  /** The log density of q under the kernel estimate, and the share of the sample with a lower log density. */
  readonly logDensity: number
  readonly lowerShare: number
  /** The coordinates of q on the two principal axes; |pc2| is its distance from the line of the first axis. */
  readonly pc1: number
  readonly pc2: number
  /** The foot of the perpendicular from q to the first principal axis. */
  readonly foot: [number, number]
  /** The mixture component most responsible for q (numbered as its matched cluster), and its responsibility in [0, 1]. */
  readonly component: number
  readonly responsibility: number
}

/** Read one point through the four summaries. */
export function readPoint(s: Summaries, q: readonly [number, number]): PointReading {
  const row = [[q[0], q[1]]]
  const cluster = toFlat(s.kmeans.predict(row))[0] ?? 0
  const centre = s.kmeans.params.centres[cluster] ?? [0, 0]
  const logDensity = toFlat(s.kde.logpdf(row))[0] ?? Number.NEGATIVE_INFINITY
  const lower = s.sampleLogDensity.filter((v) => v < logDensity).length
  const z = (toArray(s.pca.transform(row)) as number[][])[0] ?? [0, 0]
  const mean = s.pca.params.mean
  const axis = s.pca.params.components[0] ?? [1, 0]
  const proba = toFlat(s.mixture.predictProba(row))
  let component = 0
  proba.forEach((p, j) => {
    if (p > (proba[component] ?? 0)) component = j
  })
  return {
    cluster,
    centreDistance: Math.hypot(q[0] - centre[0], q[1] - centre[1]),
    logDensity,
    lowerShare: lower / s.sampleLogDensity.length,
    pc1: z[0] ?? 0,
    pc2: z[1] ?? 0,
    foot: [mean[0] + (z[0] ?? 0) * axis[0], mean[1] + (z[0] ?? 0) * axis[1]],
    component: s.componentOrder[component] ?? component,
    responsibility: proba[component] ?? 0,
  }
}
