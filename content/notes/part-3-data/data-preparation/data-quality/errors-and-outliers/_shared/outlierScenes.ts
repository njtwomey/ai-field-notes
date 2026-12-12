/**
 * Figure code for the errors-and-outliers notes: a two-cluster scene with one isolated outlier and a tight cluster of
 * outliers, and five engine detectors scored on it (classical and minimum-covariance-determinant Mahalanobis distance,
 * k-nearest-neighbour distance, local outlier factor, isolation forest) with their flagging rules.
 */
import {
  contaminationThreshold,
  flagOutliers,
  isolationForest,
  knnAlgorithm,
  localOutlierFactors,
} from 'omai-engine/anomaly'
import { minCovDet, squaredMahalanobis } from 'omai-engine/covariance'
import { makeBlobs } from 'omai-engine/datasets'
import { chi2 } from 'omai-engine/dists'
import { linalg } from 'omai-engine/numerics'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { keyFromPath } from 'omai-engine/random'
import { empiricalCovariance, mean } from 'omai-engine/stats'
import { item, toArray, toFlat } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

export type Detector = 'classical' | 'mcd' | 'knn' | 'lof' | 'iforest'

/** Where the isolated outlier and the centre of the outlier cluster sit. */
export const ISOLATED: [number, number] = [-2.5, 2.5]
export const CLUSTER_CENTRE: [number, number] = [3.2, -2.5]

/** Level of the chi-squared cut-off on squared Mahalanobis distances. */
export const CHI2_LEVEL = 0.975

export type MaskingScene = {
  /** Rows [n, 2]: 50 dense inliers, 30 sparse inliers, the isolated outlier, then the outlier cluster. */
  x: number[][]
  /** True for the planted outliers. */
  truth: boolean[]
}

/**
 * Two inlier clusters from makeBlobs (50 points at (-1.2, -0.8) with standard deviation 0.4, 30 points at (1.2, 1.0)
 * with standard deviation 0.6), one isolated outlier at (-2.5, 2.5) and `clusterSize` outliers in a tight cluster
 * (standard deviation 0.15) at (3.2, -2.5).
 */
export function maskingScene(seed: number, clusterSize: number): MaskingScene {
  const m = Math.max(1, Math.round(clusterSize))
  const { data } = makeBlobs(keyFromPath(seed, 0), {
    centers: [[-1.2, -0.8], [1.2, 1.0], CLUSTER_CENTRE],
    counts: [50, 30, m],
    sd: [0.4, 0.6, 0.15],
    shuffle: false,
  })
  const rows = toArray(data.x) as number[][]
  const x = [...rows.slice(0, 80), [...ISOLATED], ...rows.slice(80)]
  return { x, truth: x.map((_, i) => i >= 80) }
}

export type Detection = {
  scores: number[]
  threshold: number
  flagged: boolean[]
  /** The ellipse D² = threshold of a Mahalanobis detector, as x and y arrays (empty for the others). */
  ellipse: { x: number[]; y: number[] }
}

/** The chi-squared quantile with two degrees of freedom at CHI2_LEVEL (7.38). */
export const chi2Cut = (): number => item(chi2(2).ppf(CHI2_LEVEL))

/**
 * Score the scene with one detector. The two Mahalanobis detectors flag squared distances above the chi-squared cut
 * (the robust one fits FastMCD on a support of `support` times n rows); the neighbour detectors use `k` neighbours and
 * the isolation forest 100 trees on subsamples of `psi` rows; these three flag the top `fraction` of scores.
 */
export function detect(
  detector: Detector,
  x: number[][],
  o: { k: number; fraction: number; seed: number; support: number; psi: number },
): Detection {
  const none = { x: [] as number[], y: [] as number[] }
  if (detector === 'classical' || detector === 'mcd') {
    let location: number[]
    let covariance: number[][]
    if (detector === 'classical') {
      covariance = toArray(empiricalCovariance(x)) as number[][]
      location = [0, 1].map((j) => mean(x.map((r) => r[j] ?? 0)))
    } else {
      const fit = minCovDet({ supportFraction: o.support }).fit({ x }, { key: keyFromPath(o.seed, 1), explain: false })
      location = fit.params.location
      covariance = fit.params.covariance
    }
    const precision = toArray(linalg.inv(covariance)) as number[][]
    const scores = squaredMahalanobis(x, location, precision)
    const threshold = chi2Cut()
    const pts = toArray(
      covarianceEllipse(location, covariance, { confidence: CHI2_LEVEL, points: 120 }).points,
    ) as number[][]
    return {
      scores,
      threshold,
      flagged: flagOutliers(scores, threshold),
      ellipse: { x: pts.map((p) => p[0] ?? 0), y: pts.map((p) => p[1] ?? 0) },
    }
  }
  let scores: number[]
  if (detector === 'knn') {
    scores = runAlgorithm(knnAlgorithm(x, { nNeighbors: o.k, aggregation: 'mean' }), { maxSteps: 2 }).state.scores
  } else if (detector === 'lof') {
    scores = localOutlierFactors(x, { nNeighbors: o.k }).lof
  } else {
    const fit = isolationForest({ nEstimators: 100, maxSamples: o.psi }).fit(
      { x },
      { key: keyFromPath(o.seed, 2), explain: false },
    )
    scores = toFlat(fit.scoreSamples(x))
  }
  const threshold = contaminationThreshold(scores, o.fraction)
  return { scores, threshold, flagged: flagOutliers(scores, threshold), ellipse: none }
}

/** Hits, false alarms (swamping) and misses (masking) of a detection against the planted outliers. */
export function tally(flagged: readonly boolean[], truth: readonly boolean[]) {
  let hits = 0
  let falseAlarms = 0
  let misses = 0
  flagged.forEach((f, i) => {
    if (f && truth[i]) hits++
    else if (f) falseAlarms++
    else if (truth[i]) misses++
  })
  return { hits, falseAlarms, misses, outliers: hits + misses }
}
