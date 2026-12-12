/**
 * The detector comparison behind `DetectorComparison` (comparing-anomaly-detectors), in the site's stage worker: eight
 * omai-engine detectors fitted to each ADBench anomaly type (`anomaly-types.ts`) and scored by ROC AUC and average
 * precision, beside the oracle likelihood ratio. Unsupervised protocol: each detector is fitted to the unlabelled
 * rows, anomalies included, and scores the same rows.
 */

import { isolationForest, knnDetector, localOutlierFactor } from 'omai-engine/anomaly'
import { ellipticEnvelope } from 'omai-engine/covariance'
import { pca } from 'omai-engine/decomposition'
import { averagePrecisionScore, rocAucScore, rocCurve } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { oneClassSvm, svdd } from 'omai-engine/svm'
import { toArray, toFlat } from 'omai-engine/tensor'
import { anomalySet } from './anomaly-types'
import {
  ANOMALY_TYPES,
  DETECTORS,
  SETTINGS,
  type ComparisonInput,
  type DetectorId,
  type DetectorResult,
  type TypeResult,
} from './comparison'

type Detector = Exclude<DetectorId, 'oracle'>

/** Anomaly scores (higher is more anomalous) of every row of x under one detector fitted to x. */
export function detectorScores(id: Detector, x: number[][], seed: number): number[] {
  const fit = { explain: false } as const
  switch (id) {
    case 'iforest': {
      const model = isolationForest({ nEstimators: SETTINGS.trees, maxSamples: SETTINGS.subsample })
      return toFlat(model.fit({ x }, { ...fit, key: keyFromPath(seed, 9, 0) }).scoreSamples(x))
    }
    case 'lof':
      // Training factors leave each row out of its own neighbourhood.
      return [...localOutlierFactor({ nNeighbors: SETTINGS.lofK }).fit({ x }, fit).params.scores]
    case 'knn':
      return [...knnDetector({ nNeighbors: SETTINGS.knnK }).fit({ x }, fit).params.scores]
    case 'ocsvm': {
      const model = oneClassSvm.with({ nu: SETTINGS.nu, gamma: 'scale' }).fit({ x }, fit)
      return toFlat(model.decisionFunction(x)).map((v) => -v)
    }
    case 'svdd': {
      // C = 1/(nu n): the same bound on the share of rows outside as the one-class SVM.
      const model = svdd.with({ kernel: 'linear', C: 1 / (SETTINGS.nu * x.length) }).fit({ x }, fit)
      return toFlat(model.decisionFunction(x)).map((v) => -v)
    }
    case 'mahalanobis':
      return toFlat(ellipticEnvelope({ method: 'empirical' }).fit({ x }, fit).mahalanobis(x))
    case 'mcd': {
      const model = ellipticEnvelope({ method: 'mcd', nTrials: 10 })
      return toFlat(model.fit({ x }, { ...fit, key: keyFromPath(seed, 9, 1) }).mahalanobis(x))
    }
    case 'pca': {
      const model = pca.with({ nComponents: SETTINGS.components }).fit({ x }, fit)
      const back = toArray(model.inverseTransform(model.transform(x))) as number[][]
      return x.map((r, i) => r.reduce((sum, v, j) => sum + (v - back[i][j]) ** 2, 0))
    }
  }
}

function evaluate(id: DetectorId, y: number[], scores: number[]): DetectorResult {
  // The oracle is ±Infinity where one density vanishes; a large finite value keeps the ranking.
  const s = scores.map((v) => (Number.isFinite(v) ? v : v > 0 ? 1e300 : -1e300))
  const roc = rocCurve(y, s)
  return {
    id,
    scores: s,
    auc: rocAucScore(y, s).estimate.value,
    ap: averagePrecisionScore(y, s).estimate.value,
    fpr: toFlat(roc.fpr),
    tpr: toFlat(roc.tpr),
  }
}

/** Every detector on every anomaly type, with the oracle likelihood ratio last. */
export function compareDetectors(
  input: ComparisonInput,
  progress: (fraction: number) => void = () => {},
): TypeResult[] {
  const detectors = DETECTORS.filter((d) => d.id !== 'oracle').map((d) => d.id as Detector)
  const total = ANOMALY_TYPES.length * detectors.length
  let done = 0
  return ANOMALY_TYPES.map((type) => {
    const data = anomalySet(type, input)
    const results = detectors.map((id) => {
      const r = evaluate(id, data.y, detectorScores(id, data.x, input.seed))
      progress(++done / total)
      return r
    })
    results.push(evaluate('oracle', data.y, data.oracle))
    return { type, x: data.x, y: data.y, results }
  })
}
