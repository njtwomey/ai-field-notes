import { defineEstimator, kNeighboursClassifier, requireVerb, type Fitted, type LearnData } from 'omai-engine/learn'
import { gridSearchCV, type SearchOptions } from 'omai-engine/learn/model-selection'
import { accuracyScore } from 'omai-engine/metrics'
import { Generator, keyFromPath, permutation } from 'omai-engine/random'
import { fromStorage, take, toFlat, type Tensor, type TensorLike } from 'omai-engine/tensor'

/**
 * The selection problem of this sub-chapter. There are `pairs` candidate models; candidate j is a 5-nearest-neighbour
 * classifier that sees only the feature pair (x_{2j}, x_{2j+1}). Every feature is standard normal. Labels are exactly
 * balanced (half of each class, in random order). Only pair 0 carries signal: its two features are shifted by
 * ±separation/(2√2) according to the class, so the two class means of pair 0 lie `separation` apart. With separation 0
 * no candidate can beat accuracy 0.5 on new data.
 */
export interface FeaturePairsOptions {
  /** Rows. */
  n: number
  /** Candidate models, one per feature pair. */
  pairs: number
  /** Distance between the class means of pair 0, in standard deviations; 0 makes the labels pure noise. */
  separation: number
}

/** A key path for `keyFromPath(0, ...path)`: strings and integers in [0, 2^32). */
export type KeyPath = readonly (string | number)[]

/** A feature-pairs sample: features `x` [n, 2·pairs] (column k is x_k) and labels `y` [n] in {0, 1}. */
export interface FeaturePairsData {
  readonly x: Tensor
  readonly y: Tensor
}

/** A labelled sample of `n` rows from the feature-pairs problem, drawn from the keys `[...path, 'labels' | 'features']`. */
export function featurePairs(path: KeyPath, { n, pairs, separation }: FeaturePairsOptions): FeaturePairsData {
  const p = 2 * pairs
  // Half the rows (rounded down) are class 1, in an order given by a random permutation.
  const half = Math.floor(n / 2)
  const order = toFlat(permutation(keyFromPath(0, ...path, 'labels'), n))
  const labels = Float64Array.from(order, (o) => (o < half ? 1 : 0))
  const noise = new Generator(keyFromPath(0, ...path, 'features')).normal([n, p]).data
  const shift = separation / (2 * Math.SQRT2)
  const x = new Float64Array(n * p)
  for (let i = 0; i < n; i++) {
    const signed = labels[i] === 1 ? shift : -shift
    for (let k = 0; k < p; k++) x[i * p + k] = noise[i * p + k] + (k < 2 ? signed : 0)
  }
  return { x: fromStorage(x, [n, p], 'float64'), y: fromStorage(labels, [n], 'float64') }
}

/** The hyperparameter of a candidate: the index j of its feature pair. */
interface PairHyper {
  readonly j: number
}

const knn = kNeighboursClassifier({ nNeighbors: 5 })
/** Columns 2j and 2j + 1 of the features. */
const pairOf = (x: TensorLike, j: number) => take(x, [2 * j, 2 * j + 1], 1)

/** Candidate j: 5-nearest neighbours on the feature pair j only. */
export const pairCandidate = defineEstimator(
  {
    name: 'feature-pair-5nn',
    kind: 'classifier',
    fit: (data: LearnData, h: PairHyper, options) =>
      knn.fit({ x: pairOf(data.x, h.j), y: data.y }, { ...options, explain: false }).params,
    methods: (params, h: PairHyper) => {
      const predict = requireVerb(knn.revive(params), 'predict', 'pairCandidate')
      return { predict: (x: TensorLike) => predict(pairOf(x, h.j)), classes: params.classes, nFeaturesIn: 2 }
    },
  },
  { j: 0 },
)

/** The candidates j = 0, …, pairs − 1 as a grid. */
export const pairGrid = (pairs: number) => ({ j: Array.from({ length: pairs }, (_, j) => j) })

/** A grid search over the first `pairs` candidates, selecting by accuracy. */
export function pairSearch(pairs: number, data: FeaturePairsData, options: SearchOptions = {}) {
  return gridSearchCV(pairCandidate, pairGrid(pairs), data, { scoring: 'accuracy', ...options })
}

/** The accuracy of a fitted candidate on a sample. */
export function accuracyOn(model: Fitted, data: FeaturePairsData) {
  return accuracyScore(data.y, requireVerb(model, 'predict', 'featurePairs')(data.x)).estimate.value
}

/** Accuracy of candidate j fitted on `train`, measured on a large fresh `test` sample: its true accuracy, nearly. */
export function trueAccuracy(j: number, train: FeaturePairsData, test: FeaturePairsData) {
  return accuracyOn(pairCandidate.with({ j }).fit(train), test)
}
