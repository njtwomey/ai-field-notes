/**
 * The score-and-threshold figure of the anomaly-detection overview, composed from omai-engine: normal data from two
 * Gaussian clusters of different spread (makeBlobs), anomalies drawn uniformly over the square, and three detectors
 * (knnDetector, localOutlierFactor, isolationForest) fitted to clean training data and scored on held-out data and a
 * grid. The default threshold is the engine's contaminationThreshold of the training scores.
 */
import { contaminationThreshold, isolationForest, knnDetector, localOutlierFactor } from 'omai-engine/anomaly'
import { makeBlobs } from 'omai-engine/datasets'
import { keyFromPath, uniform } from 'omai-engine/random'
import { percentileOfScore, quantile } from 'omai-engine/stats'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'

export type Pt = [number, number]
export type DetectorKind = 'knn' | 'lof' | 'iforest'

export const DETECTORS: { value: DetectorKind; label: string }[] = [
  { value: 'knn', label: 'k-NN distance (k = 10)' },
  { value: 'lof', label: 'local outlier factor (k = 20)' },
  { value: 'iforest', label: 'isolation forest (100 trees)' },
]

/** Half-width of the square the anomalies are drawn from and the score map covers. */
export const LIM = 6
export const GRID_AXIS = toFlat(linspace(-LIM, LIM, 61))
/** The training false-alarm rate that sets the opening threshold. */
export const NOMINAL_FAR = 0.05
const SEED = 0

const blobs = (part: number, perCluster: number): Pt[] =>
  toArray(
    makeBlobs(keyFromPath(SEED, part), {
      centers: [
        [-2, -1],
        [2, 1.5],
      ],
      counts: [perCluster, perCluster],
      sd: [0.5, 1.2],
      shuffle: false,
    }).data.x,
  ) as Pt[]

/** 400 training points and 1,000 held-out points of normal data, and 100 anomalies uniform on the square. */
export const DATA = {
  train: blobs(0, 200),
  normal: blobs(1, 500),
  anomalies: toArray(uniform(keyFromPath(SEED, 2), [100, 2], { low: -LIM, high: LIM })) as Pt[],
}

export interface ThresholdStudy {
  readonly kind: DetectorKind
  /** Scores of the training points (leave-one-out for the neighbour scores). */
  readonly train: number[]
  readonly normal: number[]
  readonly anomalies: number[]
  /** Raw scores on the grid; rows run up the x₂ axis. */
  readonly grid: number[][]
  /** Grid scores as their percentile among the training scores, in [0, 1]. */
  readonly percentile: number[][]
  /** The (1 − NOMINAL_FAR) quantile of the training scores. */
  readonly tau: number
  /** The score axis of the histogram: from the smallest held-out score to the 99th percentile of all of them. */
  readonly lo: number
  readonly hi: number
}

/** Fits one detector to the training data and scores the training points. */
function fitScorer(kind: DetectorKind): { train: number[]; score: (x: Pt[]) => number[] } {
  const x = DATA.train
  const options = { explain: false } as const
  if (kind === 'knn') {
    const model = knnDetector({ nNeighbors: 10 }).fit({ x }, options)
    return { train: [...model.params.scores], score: (q) => toFlat(model.scoreSamples(q)) }
  }
  if (kind === 'lof') {
    const model = localOutlierFactor({ nNeighbors: 20 }).fit({ x }, options)
    return { train: [...model.params.scores], score: (q) => toFlat(model.scoreSamples(q)) }
  }
  const model = isolationForest({ nEstimators: 100, maxSamples: 256 }).fit(
    { x },
    { ...options, key: keyFromPath(SEED, 3) },
  )
  return { train: toFlat(model.scoreSamples(x)), score: (q) => toFlat(model.scoreSamples(q)) }
}

const cache = new Map<DetectorKind, ThresholdStudy>()

/** The scores of one detector on every point set and the grid (cached: each detector is fitted once). */
export function thresholdStudy(kind: DetectorKind): ThresholdStudy {
  const hit = cache.get(kind)
  if (hit) return hit
  const { train, score } = fitScorer(kind)
  const normal = score(DATA.normal)
  const anomalies = score(DATA.anomalies)
  const flat = score(GRID_AXIS.flatMap((y) => GRID_AXIS.map((x): Pt => [x, y])))
  const rows = (v: number[]) => GRID_AXIS.map((_, r) => v.slice(r * GRID_AXIS.length, (r + 1) * GRID_AXIS.length))
  const all = [...normal, ...anomalies]
  const study: ThresholdStudy = {
    kind,
    train,
    normal,
    anomalies,
    grid: rows(flat),
    percentile: rows(flat.map((v) => percentileOfScore(train, v, { kind: 'weak' }) / 100)),
    tau: contaminationThreshold(train, NOMINAL_FAR),
    lo: Math.min(...all),
    hi: quantile(all, 0.99),
  }
  cache.set(kind, study)
  return study
}

/** The operating point of threshold τ, with precision and alarm counts at an anomaly rate π. */
export interface OperatingPoint {
  /** Share of held-out normal points with score above τ. */
  readonly falseAlarmRate: number
  /** Share of anomalies with score above τ. */
  readonly detectionRate: number
  /** π · detection / (π · detection + (1 − π) · false alarms): the share of alarms that are anomalies. */
  readonly precision: number
  /** Expected true and false alarms among one million events. */
  readonly trueAlarms: number
  readonly falseAlarms: number
}

export function operatingPoint(study: ThresholdStudy, tau: number, pi: number): OperatingPoint {
  const above = (v: number[]) => v.filter((s) => s > tau).length / v.length
  const falseAlarmRate = above(study.normal)
  const detectionRate = above(study.anomalies)
  const trueAlarms = 1e6 * pi * detectionRate
  const falseAlarms = 1e6 * (1 - pi) * falseAlarmRate
  const total = trueAlarms + falseAlarms
  return { falseAlarmRate, detectionRate, precision: total > 0 ? trueAlarms / total : NaN, trueAlarms, falseAlarms }
}
