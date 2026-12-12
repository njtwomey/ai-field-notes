/**
 * Names shared by the detector comparison's stage and figure (comparing-anomaly-detectors), kept free of engine imports
 * so the page does not load the detectors.
 */

/** The four anomaly types of ADBench (Han et al. 2022). */
export type AnomalyType = 'local' | 'global' | 'dependency' | 'clustered'
export const ANOMALY_TYPES: readonly AnomalyType[] = ['local', 'global', 'dependency', 'clustered']
export const TYPE_LABELS: Record<AnomalyType, string> = {
  local: 'local',
  global: 'global',
  dependency: 'dependency',
  clustered: 'clustered',
}

/** The detectors, in table order; the oracle is the likelihood ratio, a reference rather than a detector. */
export const DETECTORS = [
  { id: 'iforest', label: 'isolation forest' },
  { id: 'lof', label: 'local outlier factor' },
  { id: 'knn', label: 'k-NN distance' },
  { id: 'ocsvm', label: 'one-class SVM' },
  { id: 'svdd', label: 'SVDD, linear kernel' },
  { id: 'mahalanobis', label: 'Mahalanobis' },
  { id: 'mcd', label: 'robust Mahalanobis (MCD)' },
  { id: 'pca', label: 'PCA reconstruction' },
  { id: 'oracle', label: 'oracle likelihood ratio' },
] as const
export type DetectorId = (typeof DETECTORS)[number]['id']

/** The detectors' settings: the common defaults of scikit-learn and PyOD. */
export const SETTINGS = { trees: 100, subsample: 256, lofK: 20, knnK: 5, nu: 0.1, components: 1 } as const

/** One detector's result on one data set. */
export interface DetectorResult {
  readonly id: DetectorId
  readonly scores: number[]
  readonly auc: number
  readonly ap: number
  readonly fpr: number[]
  readonly tpr: number[]
}

/** One anomaly type's data set and every detector's result on it, in {@link DETECTORS} order. */
export interface TypeResult {
  readonly type: AnomalyType
  readonly x: number[][]
  readonly y: number[]
  readonly results: DetectorResult[]
}

/** The study's input: contamination, rows and seed. */
export interface ComparisonInput {
  readonly contamination: number
  readonly n: number
  readonly seed: number
}
