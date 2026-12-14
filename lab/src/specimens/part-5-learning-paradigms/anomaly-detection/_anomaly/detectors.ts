/**
 * The anomaly showcase's compute, composed from omai-engine: inliers of four shapes with planted anomalies
 * (`plantedAnomalies`, from keyed uniform and normal draws), every detector behind one call (`anomalyScores`: the
 * isolation forest, LOF and k-NN distance of `anomaly`, the one-class SVM and SVDD of `svm`, classical and MCD
 * Mahalanobis distances of `covariance`, PCA reconstruction error of `decomposition`, and their mean-rank ensemble)
 * and their AUROC and average precision on the planted labels (`compareDetectors`, `metrics`).
 */
import { isolationForest, knnDetector, localOutlierFactor } from 'omai-engine/anomaly'
import { covarianceEstimator, mahalanobisDistances, minCovDet } from 'omai-engine/covariance'
import { pca } from 'omai-engine/decomposition'
import { averagePrecisionScore, rocAucScore } from 'omai-engine/metrics'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { oneClassSvm, svdd } from 'omai-engine/svm'
import { toArray, toFlat } from 'omai-engine/tensor'

export type Rows = number[][]

/** The inlier shapes of {@link plantedAnomalies}. */
export const ANOMALY_SHAPES = ['clusters', 'moons', 'ring', 'line'] as const
export type AnomalyShape = (typeof ANOMALY_SHAPES)[number]

/**
 * n points in the plane: n − m inliers from `shape` and m = round(cn) anomalies (c the contamination), uniform over
 * [−2.5, 2.5]² and redrawn while closer than `margin` to an inlier (at most 201 draws, the last then kept). Inliers
 * first, then anomalies; `y` is 1 for an anomaly. `clusters` is a tight cluster at (−1.2, 0.4) and a wide one at
 * (1, −0.3); `moons` two interleaved half-circles; `ring` a circle of radius 1.2 noisy in radius; `line` the segment
 * from (−1.6, −1) to (1.6, 1).
 */
export function plantedAnomalies(
  seed: number,
  { n = 300, contamination = 0.05, shape = 'clusters' as AnomalyShape, noise = 0.1, margin = 0.35 } = {},
): { x: Rows; y: number[] } {
  const anomalies = Math.round(n * contamination)
  const inliers = n - anomalies
  const key = (...path: (string | number)[]) => keyFromPath(0, 'lab/anomaly', seed, ...path)
  const u = toFlat(uniform(key('u'), [inliers]))
  const t = toFlat(uniform(key('t'), [inliers]))
  const e = toFlat(normal(key('e'), [inliers, 2]))
  const x: Rows = []
  for (let i = 0; i < inliers; i++) {
    const [e1, e2] = [e[2 * i], e[2 * i + 1]]
    switch (shape) {
      case 'clusters':
        // A tight cluster and a wide one, three times as spread: a single global density threshold fits neither.
        x.push(
          u[i] < 0.5
            ? [-1.2 + 1.2 * noise * e1, 0.4 + 1.2 * noise * e2]
            : [1.0 + 3.5 * noise * e1, -0.3 + 3.5 * noise * e2],
        )
        break
      case 'moons': {
        const a = Math.PI * t[i]
        x.push(
          u[i] < 0.5
            ? [Math.cos(a) - 0.5 + noise * e1, Math.sin(a) - 0.25 + noise * e2]
            : [0.5 - Math.cos(a) + noise * e1, 0.25 - Math.sin(a) + noise * e2],
        )
        break
      }
      case 'ring': {
        const a = 2 * Math.PI * u[i]
        const r = 1.2 + noise * e1
        x.push([r * Math.cos(a), r * Math.sin(a)])
        break
      }
      case 'line': {
        const s = 4 * u[i] - 2
        x.push([s * 0.8 + noise * e1, s * 0.5 + noise * e2])
        break
      }
    }
  }
  const tries = 201
  for (let j = 0; j < anomalies; j++) {
    const c = toFlat(uniform(key('anomaly', j), [tries, 2], { low: -2.5, high: 2.5 }))
    let p: [number, number] = [c[2 * tries - 2], c[2 * tries - 1]]
    for (let a = 0; a < tries; a++) {
      const q: [number, number] = [c[2 * a], c[2 * a + 1]]
      let near = Infinity
      for (let i = 0; i < inliers; i++) near = Math.min(near, Math.hypot(q[0] - x[i][0], q[1] - x[i][1]))
      if (near >= margin) {
        p = q
        break
      }
    }
    x.push(p)
  }
  return { x, y: Array.from({ length: n }, (_, i) => (i < inliers ? 0 : 1)) }
}

export type DetectorKind =
  | 'isolation-forest'
  | 'local-outlier-factor'
  | 'knn'
  | 'one-class-svm'
  | 'svdd'
  | 'mahalanobis'
  | 'robust-mahalanobis'
  | 'pca-reconstruction'
  | 'ensemble'

/** The detectors in the order the page lists them, with a display name. */
export const DETECTORS: readonly { kind: DetectorKind; name: string }[] = [
  { kind: 'isolation-forest', name: 'Isolation forest' },
  { kind: 'local-outlier-factor', name: 'Local outlier factor' },
  { kind: 'knn', name: 'k-NN distance' },
  { kind: 'one-class-svm', name: 'One-class SVM' },
  { kind: 'svdd', name: 'SVDD' },
  { kind: 'mahalanobis', name: 'Mahalanobis (classical)' },
  { kind: 'robust-mahalanobis', name: 'Mahalanobis (MCD)' },
  { kind: 'pca-reconstruction', name: 'PCA reconstruction' },
  { kind: 'ensemble', name: 'Ensemble (mean rank)' },
]

export type DetectorOptions = {
  /** Neighbours of k-NN and LOF. */
  k: number
  /** One-class SVM ν; SVDD's C is 1 / (ν n). */
  nu: number
  /** The RBF kernel's γ of the one-class SVM and SVDD. */
  gamma: number
  /** PCA reconstruction: components kept. */
  components: number
  seed: number
}

/** Training and query scores: higher is more anomalous for every detector. */
export type AnomalyScores = { train: number[]; queries: number[] | null }

const ENSEMBLE: readonly Exclude<DetectorKind, 'ensemble'>[] = [
  'isolation-forest',
  'local-outlier-factor',
  'knn',
  'robust-mahalanobis',
]

/** The share of `reference` at or below each value (the empirical cdf of a detector's training scores). */
function ecdf(reference: readonly number[], values: readonly number[]): number[] {
  const sorted = Float64Array.from(reference).sort()
  const n = sorted.length
  return values.map((v) => {
    let lo = 0
    let hi = n
    while (lo < hi) {
      const mid = (lo + hi) >> 1
      if (sorted[mid] <= v) lo = mid + 1
      else hi = mid
    }
    return lo / n
  })
}

/** PCA reconstruction error ‖x − x̂‖² of rows under a fitted principal subspace. */
function reconstructionError(model: ReturnType<ReturnType<typeof pca.with>['fit']>, rows: Rows): number[] {
  const back = toArray(model.inverseTransform(model.transform(rows))) as Rows
  return rows.map((r, i) => r.reduce((s, v, j) => s + (v - back[i][j]) ** 2, 0))
}

/**
 * Fit a detector on `train` and score the training points (k-NN and LOF leave each point out of its own neighbours)
 * and, when given, the query points; higher is more anomalous. The ensemble averages its members' scores, each
 * mapped through the empirical cdf of that member's training scores.
 */
export function anomalyScores(
  kind: DetectorKind,
  train: Rows,
  queries: Rows | null,
  o: DetectorOptions,
): AnomalyScores {
  const key = keyFromPath(0, 'lab/anomaly/detector', o.seed)
  const negated = (f: { decisionFunction: (x: Rows) => unknown }, x: Rows) =>
    Array.from(toFlat(f.decisionFunction(x) as never), (v: number) => -v)
  switch (kind) {
    case 'isolation-forest': {
      const f = isolationForest({ nEstimators: 100 }).fit({ x: train }, { key, explain: false })
      const score = (x: Rows) => Array.from(toFlat(f.scoreSamples(x)))
      return { train: score(train), queries: queries ? score(queries) : null }
    }
    case 'local-outlier-factor': {
      const f = localOutlierFactor({ nNeighbors: o.k }).fit({ x: train }, { explain: false })
      return { train: [...f.params.scores], queries: queries ? Array.from(toFlat(f.scoreSamples(queries))) : null }
    }
    case 'knn': {
      const f = knnDetector({ nNeighbors: o.k }).fit({ x: train }, { explain: false })
      return { train: [...f.params.scores], queries: queries ? Array.from(toFlat(f.scoreSamples(queries))) : null }
    }
    case 'one-class-svm':
    case 'svdd': {
      // Both are positive inside the learnt region: the anomaly score is the negated decision function.
      const f =
        kind === 'svdd'
          ? svdd
              .with({ kernel: 'rbf', gamma: o.gamma, C: Math.min(1, 1 / (o.nu * train.length)) })
              .fit({ x: train }, { explain: false })
          : oneClassSvm.with({ kernel: 'rbf', gamma: o.gamma, nu: o.nu }).fit({ x: train }, { explain: false })
      return { train: negated(f, train), queries: queries ? negated(f, queries) : null }
    }
    case 'mahalanobis':
    case 'robust-mahalanobis': {
      const p =
        kind === 'mahalanobis'
          ? covarianceEstimator({ method: 'empirical' }).fit({ x: train }).params
          : minCovDet({}).fit({ x: train }, { key, explain: false }).params
      const d = (x: Rows) => Array.from(toFlat(mahalanobisDistances(x, p.location, p.precision)))
      return { train: d(train), queries: queries ? d(queries) : null }
    }
    case 'pca-reconstruction': {
      const m = pca.with({ nComponents: o.components }).fit({ x: train })
      return { train: reconstructionError(m, train), queries: queries ? reconstructionError(m, queries) : null }
    }
    case 'ensemble': {
      const parts = ENSEMBLE.map((m) => anomalyScores(m, train, queries, o))
      const mean = (pick: (p: AnomalyScores) => number[]) => {
        const out = new Array<number>(pick(parts[0]).length).fill(0)
        for (const p of parts) ecdf(p.train, pick(p)).forEach((r, i) => (out[i] += r / parts.length))
        return out
      }
      return { train: mean((p) => p.train), queries: queries ? mean((p) => p.queries ?? []) : null }
    }
  }
}

export type DetectorComparison = { kind: DetectorKind; auroc: number; averagePrecision: number }

/** Every detector on the same points, ranked by how well its training scores put the planted anomalies first. */
export function* compareDetectors(
  train: Rows,
  labels: number[],
  o: DetectorOptions,
): Generator<number, DetectorComparison[]> {
  const out: DetectorComparison[] = []
  for (const [i, { kind }] of DETECTORS.entries()) {
    const s = anomalyScores(kind, train, null, o).train
    out.push({
      kind,
      auroc: rocAucScore(labels, s).estimate.value,
      averagePrecision: averagePrecisionScore(labels, s).estimate.value,
    })
    yield (i + 1) / DETECTORS.length
  }
  return out
}
