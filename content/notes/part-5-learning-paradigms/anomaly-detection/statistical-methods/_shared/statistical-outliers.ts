/**
 * Figure helpers for the statistical outlier detection notes, composed from omai-engine: seeded Gaussian samples,
 * classical and robust univariate summaries, covariance ellipses, the masking study of the Mahalanobis note and the
 * peaks-over-threshold tail fit. Three general methods the engine does not have yet stand in here (see
 * OMAI_ENGINE_GAPS.md, statistical-methods-1): `grubbsTest` with `generalisedEsd`, `hbosScorer` (the
 * histogram-based outlier score) and `tailProbabilityScorer` (ECOD and COPOD).
 */
import { covarianceEstimator, minCovDet, squaredMahalanobis } from 'omai-engine/covariance'
import {
  exponential,
  generalisedPareto,
  multivariateNormal,
  normal,
  studentT,
  type Distribution,
} from 'omai-engine/dists'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { keyFromPath } from 'omai-engine/random'
import {
  ecdf,
  fitGpd,
  histogram,
  mean,
  meanExcess,
  median,
  medianAbsoluteDeviation,
  quantile,
  rankdata,
  returnLevel,
  skewness,
  std,
} from 'omai-engine/stats'
import { item, toArray, toFlat } from 'omai-engine/tensor'

/** A dense matrix as rows. */
export type Matrix = number[][]

/** n rows drawn from N(location, covariance), seeded. */
export function gaussianRows(seed: number, n: number, covariance: Matrix, location?: readonly number[]): Matrix {
  const p = covariance.length
  const mvn = multivariateNormal(location ? [...location] : new Array<number>(p).fill(0), { covariance })
  return toArray(mvn.sample(keyFromPath(0, seed), [n])) as Matrix
}

/** The first number of an engine result that may be a number or a one-element tensor. */
const scalar = (v: unknown): number => (typeof v === 'number' ? v : toFlat(v as Parameters<typeof toFlat>[0])[0])

// ---------------------------------------------------------------------------------------------------------------- 1-D

/** Classical and robust location and scale of a sample: mean and SD (divisor n − 1), median and 1.4826 MAD. */
export interface Summary {
  readonly mean: number
  readonly sd: number
  readonly median: number
  /** The MAD itself, median |xᵢ − median|. */
  readonly mad: number
  /** 1.4826 × MAD, which estimates σ for Gaussian data. */
  readonly robustScale: number
}

export function summarise(x: readonly number[]): Summary {
  const m = median(x)
  const mad = medianAbsoluteDeviation(x)
  return {
    mean: mean(x),
    sd: std(x, { ddof: 1 }),
    median: m,
    mad,
    robustScale: medianAbsoluteDeviation(x, { scale: 'normal' }),
  }
}

/** Samuelson's bound: no z-score in a sample of n can exceed (n − 1)/√n. */
export const zCeiling = (n: number) => (n - 1) / Math.sqrt(n)

/** One Grubbs test on a sample. */
export interface GrubbsResult {
  /** G, the largest absolute z-score (or the largest signed one for a one-sided test). */
  readonly g: number
  /** The index of the observation that attains G. */
  readonly index: number
  /** The Student t quantile t_{1 − α/(2n), n − 2} (α/n for one side). */
  readonly t: number
  readonly critical: number
  readonly reject: boolean
}

/**
 * Grubbs' test for one outlier in a Gaussian sample (Grubbs 1950): G = max |xᵢ − x̄|/s against
 * G_crit = (n − 1)/√n · √(t² / (n − 2 + t²)) with t the 1 − α/(2n) quantile of Student's t on n − 2 degrees of freedom.
 * Stands in for a missing engine test (OMAI_ENGINE_GAPS.md, statistical-methods-1).
 */
export function grubbsTest(x: readonly number[], alpha = 0.05, side: GrubbsSide = 'two'): GrubbsResult {
  const { g, index } = grubbsStatistic(x, side)
  const { t, critical } = grubbsCritical(x.length, alpha, side)
  return { g, index, t, critical, reject: g > critical }
}

/** Which tail a Grubbs test looks at. */
export type GrubbsSide = 'two' | 'max' | 'min'

/** Grubbs' statistic G and the index of the observation that attains it. */
export function grubbsStatistic(x: readonly number[], side: GrubbsSide = 'two'): { g: number; index: number } {
  const xbar = mean(x)
  const s = std(x, { ddof: 1 })
  let g = -Infinity
  let index = 0
  x.forEach((v, i) => {
    const z = side === 'two' ? Math.abs(v - xbar) / s : side === 'max' ? (v - xbar) / s : (xbar - v) / s
    if (z > g) {
      g = z
      index = i
    }
  })
  return { g, index }
}

/** The critical value of Grubbs' test for a sample of n at level α, with the Student t quantile it comes from. */
export function grubbsCritical(n: number, alpha = 0.05, side: GrubbsSide = 'two'): { t: number; critical: number } {
  const level = side === 'two' ? alpha / (2 * n) : alpha / n
  const t = item(studentT(n - 2).ppf(1 - level))
  return { t, critical: ((n - 1) / Math.sqrt(n)) * Math.sqrt((t * t) / (n - 2 + t * t)) }
}

/** The steps of Rosner's generalised ESD test. */
export interface EsdResult {
  /** R_j, the Grubbs statistic of step j. */
  readonly statistics: number[]
  /** λ_j, its critical value for the sample size n − j + 1. */
  readonly criticals: number[]
  /** The value removed at each step. */
  readonly removed: number[]
  /** The largest j with R_j > λ_j (0 when none). */
  readonly outliers: number
}

/**
 * Rosner's generalised extreme studentised deviate test for up to `maxOutliers` outliers (Rosner 1983): repeat Grubbs'
 * statistic, removing the most extreme value each time, and declare the largest j with R_j > λ_j. Stands in for a
 * missing engine test (OMAI_ENGINE_GAPS.md, statistical-methods-1).
 */
export function generalisedEsd(x: readonly number[], maxOutliers: number, alpha = 0.05): EsdResult {
  let rest = [...x]
  const statistics: number[] = []
  const criticals: number[] = []
  const removed: number[] = []
  let outliers = 0
  for (let j = 1; j <= maxOutliers && rest.length >= 3; j++) {
    const r = grubbsTest(rest, alpha)
    statistics.push(r.g)
    criticals.push(r.critical)
    removed.push(rest[r.index])
    if (r.reject) outliers = j
    rest = rest.filter((_, i) => i !== r.index)
  }
  return { statistics, criticals, removed, outliers }
}

// ---------------------------------------------------------------------------------------------------------------- 2-D

/**
 * The boundary of the ellipse {x : (x − μ)ᵀ Σ⁻¹ (x − μ) = r2} of a 2 × 2 covariance, as x and y arrays (engine
 * covarianceEllipse at √r2 standard deviations).
 *
 * @param location - The centre μ.
 * @param covariance - The 2 × 2 covariance Σ.
 * @param r2 - The squared radius, e.g. the 0.975 quantile of χ²₂ (7.38) for a 97.5% region.
 * @param k - Points on the boundary.
 */
export function ellipse(
  location: readonly number[],
  covariance: Matrix,
  r2: number,
  k = 96,
): { x: number[]; y: number[] } {
  const pts = toArray(covarianceEllipse([...location], covariance, { nStd: Math.sqrt(r2), points: k }).points) as Matrix
  // Repeat the first point so a line layer closes the loop.
  const closed = [...pts, pts[0]]
  return { x: closed.map((p) => p[0]), y: closed.map((p) => p[1]) }
}

/** The correlation of a 2 × 2 covariance. */
export const correlationOf = (c: Matrix) => c[0][1] / Math.sqrt(c[0][0] * c[1][1])

/** A location and covariance with each row's squared Mahalanobis distance under them. */
export interface EllipticFit {
  readonly location: number[]
  readonly covariance: Matrix
  readonly d2: number[]
}

/** The classical fit (sample mean and covariance) and the reweighted minimum covariance determinant (FastMCD). */
export function classicalAndRobust(x: Matrix): { classical: EllipticFit; mcd: EllipticFit } {
  const c = covarianceEstimator({ method: 'empirical' }).fit({ x }).params
  const m = minCovDet({}).fit({ x }).params
  return {
    classical: { location: c.location, covariance: c.covariance, d2: squaredMahalanobis(x, c.location, c.precision) },
    mcd: { location: m.location, covariance: m.covariance, d2: squaredMahalanobis(x, m.location, m.precision) },
  }
}

// ------------------------------------------------------------------------------------------------- per-feature scores

/** A fitted per-feature outlier score: higher is more anomalous. */
export type Scorer = (rows: Matrix) => number[]

/**
 * The histogram-based outlier score (Goldstein and Dengel 2012): one histogram of `bins` equal-width bins per feature
 * over the training range, heights divided by the tallest bin, and HBOS(x) = Σⱼ log(1/hⱼ(xⱼ)). A value in an empty bin
 * or outside the range gets the height of half an observation, 0.5/(largest count). Stands in for a missing engine
 * detector (OMAI_ENGINE_GAPS.md, statistical-methods-1).
 */
export function hbosScorer(train: Matrix, bins: number): Scorer {
  const p = train[0]?.length ?? 0
  const features = Array.from({ length: p }, (_, j) => {
    const h = histogram(
      train.map((r) => r[j]),
      { bins },
    )
    const counts = toFlat(h.counts)
    const edges = toFlat(h.edges)
    const top = Math.max(...counts)
    const floor = 0.5 / top
    const heights = counts.map((c) => Math.max(c / top, floor))
    const lo = edges[0]
    const hi = edges[edges.length - 1]
    const width = (hi - lo) / bins
    return (v: number) => {
      if (v < lo || v > hi || width <= 0) return Math.log(1 / floor)
      const b = Math.min(Math.floor((v - lo) / width), bins - 1)
      return Math.log(1 / heights[b])
    }
  })
  return (rows) => rows.map((r) => features.reduce((s, f, j) => s + f(r[j]), 0))
}

/**
 * Tail-probability scores from per-feature empirical distribution functions: ECOD (Li et al. 2022) and COPOD (Li et
 * al. 2020) compute the same quantity. For feature j the left tail is F̂ⱼ(z) = #{Xᵢⱼ ≤ z}/n and the right tail
 * #{Xᵢⱼ ≥ z}/n. The score is the largest of −Σⱼ log(left), −Σⱼ log(right) and the skewness-chosen sum (left tail
 * where the feature's skewness is negative). With `inSample` false a query is counted as one more observation, so its
 * tail probability is at least 1/(n + 1). Stands in for a missing engine detector (OMAI_ENGINE_GAPS.md,
 * statistical-methods-1).
 */
export function tailProbabilityScorer(train: Matrix): (rows: Matrix, inSample: boolean) => number[] {
  const n = train.length
  const p = train[0]?.length ?? 0
  const features = Array.from({ length: p }, (_, j) => {
    const col = train.map((r) => r[j])
    return { left: ecdf(col), right: ecdf(col.map((v) => -v)), negative: skewness(col) < 0 }
  })
  return (rows, inSample) => {
    const adjust = (f: number) => (inSample ? f : (n * f + 1) / (n + 1))
    const sums = rows.map(() => [0, 0, 0])
    features.forEach((f, j) => {
      const left = toFlat(f.left.evaluate(rows.map((r) => r[j])))
      const right = toFlat(f.right.evaluate(rows.map((r) => -r[j])))
      rows.forEach((_, i) => {
        const l = -Math.log(adjust(left[i]))
        const r = -Math.log(adjust(right[i]))
        sums[i][0] += l
        sums[i][1] += r
        sums[i][2] += f.negative ? l : r
      })
    })
    return sums.map((s) => Math.max(s[0], s[1], s[2]))
  }
}

/** The rank of each score among all of them, 1 for the largest; ties in order of appearance (engine rankdata). */
export const ranks = (scores: readonly number[]): number[] =>
  toFlat(
    rankdata(
      scores.map((s) => -s),
      { method: 'ordinal' },
    ),
  )

// ------------------------------------------------------------------------------------------------- peaks over threshold

/** The score distributions of the tail figure. */
export type TailSource = 't3' | 't5' | 'gaussian' | 'exponential'

/** The engine distribution and the true GPD shape of each source. */
export const TAIL_SOURCES: Record<TailSource, { label: string; dist: Distribution; xi: number }> = {
  t3: { label: "Student's t, 3 degrees of freedom (ξ = 1/3)", dist: studentT(3), xi: 1 / 3 },
  t5: { label: "Student's t, 5 degrees of freedom (ξ = 0.2)", dist: studentT(5), xi: 0.2 },
  gaussian: { label: 'standard Gaussian (ξ = 0)', dist: normal(0, 1), xi: 0 },
  exponential: { label: 'exponential, rate 1 (ξ = 0)', dist: exponential(1), xi: 0 },
}

/** n seeded draws from a source, sorted ascending. */
export function tailSample(source: TailSource, n: number, seed: number): number[] {
  return toFlat(TAIL_SOURCES[source].dist.sample(keyFromPath(0, seed), [n])).sort((a, b) => a - b)
}

/** The empirical quantile of a sample (linear interpolation). */
export const sampleQuantile = (x: readonly number[], p: number) => scalar(quantile(x, p))

/** A peaks-over-threshold fit and the threshold it implies for a false-alarm probability q. */
export interface PotFit {
  readonly threshold: number
  /** N_t, the number of observations above the threshold. */
  readonly exceedances: number
  readonly xi: number
  readonly sigma: number
  /** z_q = t + σ/ξ ((qn/N_t)^(−ξ) − 1), the score exceeded with probability q. */
  readonly zq: number
  /** Its 95% delta-method interval. */
  readonly interval: [number, number]
  /** The Gaussian answer: mean + SD × Φ⁻¹(1 − q). */
  readonly gaussian: number
}

/** Fit a generalised Pareto distribution to the values above `t` (engine fitGpd) and read off z_q (returnLevel). */
export function potFit(sorted: readonly number[], t: number, q: number): PotFit | null {
  const n = sorted.length
  const above = sorted.filter((v) => v > t)
  const gaussian = mean(sorted) + std(sorted, { ddof: 1 }) * item(normal(0, 1).ppf(1 - q))
  if (above.length < 10) return null
  const fit = fitGpd(above, { threshold: t })
  const rl = returnLevel(fit, 1 / q, { kind: 'gpd', rate: above.length / n })
  return {
    threshold: t,
    exceedances: above.length,
    xi: fit.params.shape,
    sigma: fit.params.scale,
    zq: rl.value,
    interval: rl.interval ? [rl.interval[0], rl.interval[1]] : [NaN, NaN],
    gaussian,
  }
}

/** P(X > z) under a fitted tail, (N_t/n)(1 + ξ(z − t)/σ)^(−1/ξ), at each z ≥ t. */
export function potSurvival(fit: PotFit, n: number, z: readonly number[]): number[] {
  const tail = toFlat(generalisedPareto(fit.threshold, fit.sigma, fit.xi).sf(z.map((v) => Math.max(v, fit.threshold))))
  return tail.map((s) => (fit.exceedances / n) * s)
}

/** The score a source exceeds with probability q, from its inverse survival function. */
export const trueExceedanceQuantile = (source: TailSource, q: number) => item(TAIL_SOURCES[source].dist.isf(q))

/** P(X > z) under a Gaussian fitted to the sample by its mean and SD. */
export const gaussianSurvival = (sample: readonly number[], z: readonly number[]) =>
  toFlat(normal(mean(sample), std(sample, { ddof: 1 })).sf(z))

/** The true survival function of a source at each z. */
export const trueSurvival = (source: TailSource, z: readonly number[]) => toFlat(TAIL_SOURCES[source].dist.sf(z))

/** The mean excess e(u) = E[X − u | X > u] at thresholds (engine meanExcess). */
export function meanExcessCurve(sorted: readonly number[], thresholds: readonly number[]) {
  const m = meanExcess(sorted, { thresholds })
  return { u: toFlat(m.thresholds), e: toFlat(m.meanExcess), lower: toFlat(m.lower), upper: toFlat(m.upper) }
}
