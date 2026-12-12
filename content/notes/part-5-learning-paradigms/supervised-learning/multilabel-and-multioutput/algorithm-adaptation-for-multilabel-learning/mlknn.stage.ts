/**
 * ML-kNN against binary relevance over k-nearest neighbours on four labels of very different frequency, in the stage
 * worker. ML-kNN (the `fitMlKnn` stand-in, built on omai `kNearest`) turns each label's neighbour count into a
 * posterior with Bayes' rule; binary relevance over omai `kNeighboursClassifier` takes a majority vote of the same
 * neighbours. Both are scored on 2000 held-out rows with omai's multilabel metrics.
 */
import { binaryRelevance, kNeighboursClassifier } from 'omai-engine/learn'
import { f1Score, hammingLoss, subsetAccuracy } from 'omai-engine/metrics'
import { toArray } from 'omai-engine/tensor'
import { fitMlKnn, mlKnnPosterior } from '../_shared/ml-knn'
import { frequencyLabels } from '../_shared/multilabel-data'

export interface MlKnnInput {
  readonly k: number
  readonly smoothing: number
  /** Prevalence of the rarest label. */
  readonly rare: number
  readonly n: number
  readonly seed: number
}

export interface Scores {
  readonly subset: number
  readonly hamming: number
  readonly micro: number
  readonly macro: number
  /** F1 of each label. */
  readonly perLabel: number[]
}

export interface MlKnnResult {
  readonly input: MlKnnInput
  /** Label priors, `[labels]`. */
  readonly prior: number[]
  /** Posterior `P(label | count = c)`, `[labels][k + 1]`. */
  readonly posterior: number[][]
  /** Training rows with count `c`, split by whether they carry the label: `[labels][k + 1]`. */
  readonly withLabel: number[][]
  readonly withoutLabel: number[][]
  /** The smallest count at which ML-kNN predicts the label (Infinity if none). */
  readonly cut: number[]
  readonly mlknn: Scores
  readonly brknn: Scores
}

const N_TEST = 2000

/** Fit both methods and score them. */
export function mlKnnStudy(input: MlKnnInput, progress: (fraction: number) => void): MlKnnResult {
  const { k, smoothing, rare, n, seed } = input
  const train = frequencyLabels(seed, 1, n, rare)
  const test = frequencyLabels(seed, 2, N_TEST, rare)
  const model = fitMlKnn(train, k, smoothing)
  progress(0.3)
  const labels = train.y[0].length
  // The training counts behind the likelihoods: present[l][c] = (s + rows) / (s (k + 1) + total), so invert it.
  const totals = Array.from({ length: labels }, (_, l) => train.y.reduce((a, r) => a + r[l], 0))
  const withLabel = model.present.map((row, l) =>
    row.map((v) => Math.round(v * (smoothing * (k + 1) + totals[l]) - smoothing)),
  )
  const withoutLabel = model.absent.map((row, l) =>
    row.map((v) => Math.round(v * (smoothing * (k + 1) + n - totals[l]) - smoothing)),
  )
  const cut = model.posterior.map((row) => {
    const c = row.findIndex((p) => p >= 0.5)
    return c < 0 ? Number.POSITIVE_INFINITY : c
  })
  const score = (pred: number[][]): Scores => ({
    subset: subsetAccuracy(test.y, pred).estimate.value,
    hamming: hammingLoss(test.y, pred).estimate.value,
    micro: f1Score(test.y, pred, { average: 'micro', zeroDivision: 0 }).estimate.value,
    macro: f1Score(test.y, pred, { average: 'macro', zeroDivision: 0 }).estimate.value,
    perLabel: Array.from(
      { length: labels },
      (_, l) =>
        f1Score(
          test.y.map((r) => r[l]),
          pred.map((r) => r[l]),
          { zeroDivision: 0 },
        ).estimate.value,
    ),
  })
  const { posterior } = mlKnnPosterior(model, test.x)
  const mlknn = score(posterior.map((r) => r.map((p) => (p >= 0.5 ? 1 : 0))))
  progress(0.7)
  const br = binaryRelevance(kNeighboursClassifier({ nNeighbors: k })).fit(train)
  const brknn = score(toArray(br.predict(test.x)) as number[][])
  return {
    input,
    prior: model.prior,
    posterior: model.posterior,
    withLabel,
    withoutLabel,
    cut,
    mlknn,
    brknn,
  }
}
