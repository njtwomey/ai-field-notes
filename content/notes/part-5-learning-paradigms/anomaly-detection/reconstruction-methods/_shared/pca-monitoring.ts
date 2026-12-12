/**
 * Figure helpers for the PCA reconstruction-error note, composed from omai-engine: the engine's `pca` (fitted with
 * every component, then cut to k with `pcaVerbs`) gives the scores and reconstructions, `standardScaler` the
 * standardisation, `multivariateNormal` the seeded data, and `chi2`, `fDistribution` and `normal` the quantiles of
 * the control limits, `covarianceEllipse` and `squaredMahalanobis` the Mahalanobis comparison. Hotelling's T², the Q statistic with its per-variable contributions, and the Box and
 * Jackson-Mudholkar limits stand in for a missing engine PCA detector (OMAI_ENGINE_GAPS.md, evaluation-1 and
 * reconstruction-methods-1).
 */
import { squaredMahalanobis } from 'omai-engine/covariance'
import { pca, pcaVerbs, type PcaParams } from 'omai-engine/decomposition'
import { chi2, fDistribution, multivariateNormal, normal } from 'omai-engine/dists'
import { standardScaler } from 'omai-engine/learn/preprocessing'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { keyFromPath } from 'omai-engine/random'
import { item, toArray } from 'omai-engine/tensor'

/** A dense matrix as rows. */
export type Matrix = number[][]

const sum = (v: readonly number[]) => v.reduce((a, b) => a + b, 0)

// ------------------------------------------------------------------------------------------------------ control limits

/** Which limit to put on T²: χ²_k for known parameters, or the F limit for a mean and covariance estimated from n rows. */
export type T2Method = 'chi2' | 'f'

/**
 * The control limit of Hotelling's T² at false-alarm rate α: the 1 − α quantile of χ²_k, or of
 * k(n − 1)(n + 1)/(n(n − k)) · F_{k, n − k} for a new row when the mean and covariance come from n rows (Tracy et al.
 * 1992). Stands in for a missing engine function (OMAI_ENGINE_GAPS.md, reconstruction-methods-1).
 */
export function t2Limit(k: number, alpha: number, method: T2Method = 'chi2', n = Infinity): number {
  if (method === 'chi2' || !Number.isFinite(n)) return item(chi2(k).ppf(1 - alpha))
  const scale = (k * (n - 1) * (n + 1)) / (n * (n - k))
  return scale * item(fDistribution(k, n - k).ppf(1 - alpha))
}

/** The sums θ_r = Σ λ_j^r over the discarded eigenvalues, r = 1, 2, 3. */
export function thetas(discarded: readonly number[]): [number, number, number] {
  return [sum(discarded), sum(discarded.map((l) => l * l)), sum(discarded.map((l) => l * l * l))]
}

/** Which approximation to the distribution of Q sets its limit. */
export type QMethod = 'box' | 'jackson-mudholkar'

/**
 * The control limit of Q = Σ_{j > k} λ_j z_j² at false-alarm rate α from the discarded eigenvalues: Box's scaled
 * chi-square g χ²_h with g = θ₂/θ₁ and h = θ₁²/θ₂ (Box 1954), or Jackson and Mudholkar's normal approximation to
 * (Q/θ₁)^{h₀} (Jackson and Mudholkar 1979). Stands in for a missing engine function (OMAI_ENGINE_GAPS.md,
 * reconstruction-methods-1).
 */
export function qLimit(discarded: readonly number[], alpha: number, method: QMethod = 'jackson-mudholkar'): number {
  const [t1, t2, t3] = thetas(discarded)
  if (t1 <= 0) return 0
  if (method === 'box') {
    const g = t2 / t1
    const h = (t1 * t1) / t2
    return g * item(chi2(h).ppf(1 - alpha))
  }
  const h0 = 1 - (2 * t1 * t3) / (3 * t2 * t2)
  const c = item(normal(0, 1).ppf(1 - alpha))
  const inner = (c * Math.sqrt(2 * t2 * h0 * h0)) / t1 + 1 + (t2 * h0 * (h0 - 1)) / (t1 * t1)
  return t1 * inner ** (1 / h0)
}

// ------------------------------------------------------------------------------------------------------------- monitor

/** T², Q and the pieces they come from, one entry per row. */
export interface MonitorScores {
  /** Scores t_j on the kept components, [n][k]. */
  readonly scores: Matrix
  /** Reconstructions from k components, [n][p]. */
  readonly reconstruction: Matrix
  /** Hotelling's T² = Σ_{j ≤ k} t_j² / λ_j. */
  readonly t2: number[]
  /** Q = ‖x − x̂‖². */
  readonly q: number[]
  /** Each variable's share of Q, (x_i − x̂_i)², [n][p]. */
  readonly contributions: Matrix
}

/** A PCA model of normal data cut to k components, with T², Q and their limits. */
export interface PcaMonitor {
  readonly k: number
  readonly n: number
  readonly mean: number[]
  /** The kept components, [k][p]. */
  readonly components: Matrix
  /** Every eigenvalue of the sample covariance (divisor n − 1), largest first. */
  readonly eigenvalues: number[]
  /** The eigenvalues of the discarded directions. */
  readonly discarded: number[]
  readonly score: (x: Matrix) => MonitorScores
  readonly t2Limit: (alpha: number, method?: T2Method) => number
  readonly qLimit: (alpha: number, method?: QMethod) => number
}

/**
 * Fit the engine's PCA with every component to the normal rows, keep the first k, and score new rows by T² and Q.
 * Stands in for a missing engine PCA detector (OMAI_ENGINE_GAPS.md, evaluation-1).
 */
export function pcaMonitor(x: Matrix, k: number): PcaMonitor {
  const full = pca.with({ nComponents: null }).fit({ x }).params
  const eigenvalues = [...full.explainedVariance]
  const kk = Math.max(1, Math.min(k, eigenvalues.length))
  const discarded = eigenvalues.slice(kk)
  const kept: PcaParams = {
    ...full,
    components: full.components.slice(0, kk),
    explainedVariance: eigenvalues.slice(0, kk),
    explainedVarianceRatio: full.explainedVarianceRatio.slice(0, kk),
    singularValues: full.singularValues.slice(0, kk),
    noiseVariance: discarded.length > 0 ? sum(discarded) / discarded.length : 0,
  }
  const verbs = pcaVerbs(kept)
  const lambda = kept.explainedVariance
  const score = (rows: Matrix): MonitorScores => {
    if (rows.length === 0) return { scores: [], reconstruction: [], t2: [], q: [], contributions: [] }
    const scores = toArray(verbs.transform(rows)) as Matrix
    const reconstruction = toArray(verbs.inverseTransform(scores)) as Matrix
    const contributions = rows.map((r, i) => r.map((v, j) => (v - reconstruction[i][j]) ** 2))
    return {
      scores,
      reconstruction,
      t2: scores.map((s) => s.reduce((a, t, j) => a + (t * t) / lambda[j], 0)),
      q: contributions.map(sum),
      contributions,
    }
  }
  return {
    k: kk,
    n: x.length,
    mean: [...full.mean],
    components: kept.components.map((c) => [...c]),
    eigenvalues,
    discarded,
    score,
    t2Limit: (alpha, method = 'f') => t2Limit(kk, alpha, method, x.length),
    qLimit: (alpha, method = 'jackson-mudholkar') => qLimit(discarded, alpha, method),
  }
}

// ------------------------------------------------------------------------------------------------------ the 2-D picture

/** The two-variable picture: one kept component, its T² and Q limits drawn as a rectangle, and the Mahalanobis ellipse. */
export interface PlaneSplit {
  readonly monitor: PcaMonitor
  readonly mean: [number, number]
  /** The kept direction v₁ and the residual direction v₂ = v₁ turned by 90°. */
  readonly v1: [number, number]
  readonly v2: [number, number]
  readonly t2Limit: number
  readonly qLimit: number
  /** The χ²₂ quantile that bounds d² at the same false-alarm rate. */
  readonly d2Limit: number
  /** The region where both statistics pass: |t₁| ≤ √(T²_α λ₁) and |t₂| ≤ √Q_α, as a closed outline. */
  readonly box: { x: number[]; y: number[] }
  /** The first principal axis across the plot. */
  readonly axis: { x: number[]; y: number[] }
  /** The covariance ellipse d² = χ²₂,₁₋α of the fitted Gaussian. */
  readonly ellipse: { x: number[]; y: number[] }
  /** Scores, reconstruction, T², Q and d² of one point. */
  readonly at: (p: [number, number]) => {
    t1: number
    t2: number
    hat: [number, number]
    T2: number
    Q: number
    d2: number
  }
}

/** Fit the monitor with k = 1 to two-variable rows and lay out the limits of T², Q and d² at false-alarm rate α. */
export function planeSplit(x: Matrix, alpha: number, reach = 12): PlaneSplit {
  const monitor = pcaMonitor(x, 1)
  const [m0, m1] = monitor.mean
  const [a, b] = monitor.components[0]
  const v1: [number, number] = [a, b]
  const v2: [number, number] = [-b, a]
  const [l1, l2] = monitor.eigenvalues
  const t2Lim = monitor.t2Limit(alpha)
  // One discarded eigenvalue: Box's scaled chi-square is exact.
  const qLim = monitor.qLimit(alpha, 'box')
  const d2Limit = item(chi2(2).ppf(1 - alpha))
  const u = Math.sqrt(t2Lim * l1)
  const w = Math.sqrt(qLim)
  const corner = (s: number, r: number) => [m0 + s * u * v1[0] + r * w * v2[0], m1 + s * u * v1[1] + r * w * v2[1]]
  const ring = [corner(1, 1), corner(-1, 1), corner(-1, -1), corner(1, -1), corner(1, 1)]
  const covariance = [
    [l1 * a * a + l2 * b * b, (l1 - l2) * a * b],
    [(l1 - l2) * a * b, l1 * b * b + l2 * a * a],
  ]
  const outline = toArray(
    covarianceEllipse([m0, m1], covariance, { confidence: 1 - alpha, points: 120 }).points,
  ) as Matrix
  const precision = [
    [(a * a) / l1 + (b * b) / l2, a * b * (1 / l1 - 1 / l2)],
    [a * b * (1 / l1 - 1 / l2), (b * b) / l1 + (a * a) / l2],
  ]
  return {
    monitor,
    mean: [m0, m1],
    v1,
    v2,
    t2Limit: t2Lim,
    qLimit: qLim,
    d2Limit,
    box: { x: ring.map((r) => r[0]), y: ring.map((r) => r[1]) },
    axis: { x: [m0 - reach * a, m0 + reach * a], y: [m1 - reach * b, m1 + reach * b] },
    ellipse: { x: outline.map((r) => r[0]), y: outline.map((r) => r[1]) },
    at: (p) => {
      const s = monitor.score([p])
      return {
        t1: s.scores[0][0],
        t2: (p[0] - m0) * v2[0] + (p[1] - m1) * v2[1],
        hat: [s.reconstruction[0][0], s.reconstruction[0][1]],
        T2: s.t2[0],
        Q: s.q[0],
        d2: squaredMahalanobis([p], [m0, m1], precision)[0],
      }
    },
  }
}

// ----------------------------------------------------------------------------------------------------- simulated data

/** n rows from N(location, covariance), seeded. */
export function gaussianRows(seed: number, stream: number, n: number, covariance: Matrix, location?: number[]): Matrix {
  const mvn = multivariateNormal(location ?? new Array<number>(covariance.length).fill(0), { covariance })
  return toArray(mvn.sample(keyFromPath(seed, stream), [n])) as Matrix
}

/** The two-variable example of the note: λ₁ = 4 along (1, 1)/√2 and λ₂ = 0.25 along (1, −1)/√2. */
export const EXAMPLE_COVARIANCE: Matrix = [
  [2.125, 1.875],
  [1.875, 2.125],
]

/** Sensors of the simulated process. */
export const SENSORS = 8
/** Loadings of the two latent drivers (throughput, then a temperature contrast between the two halves). */
export const LOADINGS: Matrix = [
  [0.9, 0.5],
  [0.8, 0.4],
  [0.85, 0.3],
  [0.7, 0.6],
  [0.9, -0.5],
  [0.75, -0.4],
  [0.8, -0.6],
  [0.85, -0.3],
]
/** Standard deviation of each sensor's own noise. */
export const NOISE_SD = 0.3
/** The sensor the sensor fault hits (index 2, sensor 3). */
export const FAULTY_SENSOR = 2

/** The covariance of the sensors: W Wᵀ + σ² I. */
export function processCovariance(): Matrix {
  return LOADINGS.map((a, i) => LOADINGS.map((b, j) => a[0] * b[0] + a[1] * b[1] + (i === j ? NOISE_SD * NOISE_SD : 0)))
}

/** The faults the monitoring figure injects. */
export type Fault = 'none' | 'process' | 'sensor'

/** A training set of normal rows and a test stream with a fault from step onset, both standardised by the training fit. */
export interface ProcessRun {
  readonly train: Matrix
  readonly test: Matrix
  /** Each sensor's standard deviation in the training rows (raw units). */
  readonly scale: number[]
}

/**
 * Normal operation of the eight-sensor process for training, then a test stream whose rows from `onset` carry a fault:
 * a shift of `size` standard deviations of the first latent driver (`process`, along the normal subspace), or a bias
 * of `size` standard deviations on sensor 3 (`sensor`, across it). Both sets are standardised with the training fit.
 */
export function simulateProcess(
  seed: number,
  nTrain: number,
  nTest: number,
  onset: number,
  fault: Fault,
  size: number,
): ProcessRun {
  const sigma = processCovariance()
  const rawTrain = gaussianRows(seed, 1, nTrain, sigma)
  const rawTest = gaussianRows(seed, 2, nTest, sigma).map((r, i) =>
    i < onset || fault === 'none'
      ? r
      : fault === 'process'
        ? r.map((v, j) => v + size * LOADINGS[j][0])
        : r.map((v, j) => (j === FAULTY_SENSOR ? v + size * Math.sqrt(sigma[j][j]) : v)),
  )
  const scaler = standardScaler().fit({ x: rawTrain })
  return {
    train: toArray(scaler.transform(rawTrain)) as Matrix,
    test: toArray(scaler.transform(rawTest)) as Matrix,
    scale: [...scaler.params.scale],
  }
}
