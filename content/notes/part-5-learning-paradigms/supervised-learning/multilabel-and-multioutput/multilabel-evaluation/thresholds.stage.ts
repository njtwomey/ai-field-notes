/**
 * Multilabel metrics against a shared decision threshold, in the stage worker. Four labels come from
 * `frequencyLabels` (prevalences 0.5, 0.3, 0.15 and `rare`; label 1 has a curved boundary, the others straight
 * ones). Two classifiers, each omai `binaryRelevance`, are fitted on the same rows: logistic regression (omai
 * `multinomial`) and k-nearest neighbours (omai `kNeighboursClassifier`). On 2000 held-out rows each classifier's
 * label probabilities are cut at every threshold of a grid and scored with omai's `hammingLoss`, `subsetAccuracy` and
 * `f1Score` (micro, macro and per-example averages; a row with no true and no predicted label scores 1); the threshold-free ranking metrics (`coverageError`,
 * `labelRankingLoss`, `labelRankingAveragePrecisionScore`) use the probabilities directly.
 */
import { binaryRelevance, kNeighboursClassifier } from 'omai-engine/learn'
import { multinomial } from 'omai-engine/linear'
import {
  coverageError,
  f1Score,
  hammingLoss,
  labelRankingAveragePrecisionScore,
  labelRankingLoss,
  subsetAccuracy,
} from 'omai-engine/metrics'
import { toArray } from 'omai-engine/tensor'
import { frequencyLabels } from '../_shared/multilabel-data'
import { decide } from '../_shared/reductions'

export interface ThresholdInput {
  readonly rare: number
  readonly n: number
  readonly neighbours: number
  readonly seed: number
}

/** The metric names, in drawing order; Hamming is reported as 1 - Hamming loss so that higher is better throughout. */
export const METRIC_NAMES = ['1 − Hamming loss', 'subset accuracy', 'micro F1', 'macro F1', 'example-based F1'] as const

/** One classifier's metrics along the threshold grid, `[metric][threshold]`, and its ranking metrics. */
export interface ClassifierCurves {
  readonly name: string
  readonly curves: number[][]
  readonly coverage: number
  readonly rankingLoss: number
  readonly averagePrecision: number
  /** The share of held-out rows on which each label is present, `[labels]`. */
  readonly prevalence: number[]
}

export interface ThresholdResult {
  readonly input: ThresholdInput
  readonly thresholds: number[]
  readonly classifiers: ClassifierCurves[]
}

export const THRESHOLDS = Array.from({ length: 49 }, (_, i) => (i + 1) / 50)
const N_TEST = 2000

/** Fit both classifiers and score them at every threshold. */
export function thresholdStudy(input: ThresholdInput, progress: (fraction: number) => void): ThresholdResult {
  const { rare, n, neighbours, seed } = input
  const train = frequencyLabels(seed, 1, n, rare)
  const test = frequencyLabels(seed, 2, N_TEST, rare)
  const labels = test.y[0].length
  const prevalence = Array.from({ length: labels }, (_, j) => test.y.reduce((a, r) => a + r[j], 0) / N_TEST)
  const models = [
    { name: 'logistic regression', est: binaryRelevance(multinomial({ alpha: 1e-3 })) },
    {
      name: `${neighbours}-nearest neighbours`,
      est: binaryRelevance(kNeighboursClassifier({ nNeighbors: neighbours })),
    },
  ]
  const classifiers = models.map((m, k) => {
    const fitted = m.est.fit(train)
    const proba = fitted.predictProba
    if (!proba) throw new Error('thresholdStudy: the classifier has no predictProba')
    const p = toArray(proba(test.x)) as number[][]
    const curves: number[][] = METRIC_NAMES.map(() => [])
    for (const t of THRESHOLDS) {
      const pred = decide(p, t)
      curves[0].push(1 - hammingLoss(test.y, pred).estimate.value)
      curves[1].push(subsetAccuracy(test.y, pred).estimate.value)
      curves[2].push(f1Score(test.y, pred, { average: 'micro' }).estimate.value)
      curves[3].push(f1Score(test.y, pred, { average: 'macro' }).estimate.value)
      curves[4].push(f1Score(test.y, pred, { average: 'samples', zeroDivision: 1 }).estimate.value)
    }
    progress((k + 1) / models.length)
    return {
      name: m.name,
      curves,
      coverage: coverageError(test.y, p).estimate.value,
      rankingLoss: labelRankingLoss(test.y, p).estimate.value,
      averagePrecision: labelRankingAveragePrecisionScore(test.y, p).estimate.value,
      prevalence,
    }
  })
  return { input, thresholds: THRESHOLDS, classifiers }
}
