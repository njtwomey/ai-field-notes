/**
 * The study behind the ensemble-methods-for-imbalance figure: a plain random forest and one balanced ensemble
 * (balanced random forest, balanced bagging, EasyEnsemble or RUSBoost, all from omai-engine/ensembles) trained on the
 * same imbalanced two-Gaussian sample, scored on a large test sample at the same prevalence and on a grid for the
 * probability surface. Pure computation on engine calls, run in the stage worker by balanced-ensembles.stage.ts.
 */
import { gaussianClasses } from 'omai-engine/datasets'
import {
  adaBoostClassifier,
  balancedBaggingClassifier,
  balancedRandomForestClassifier,
  easyEnsembleClassifier,
  randomForestClassifier,
  rusBoostClassifier,
} from 'omai-engine/ensembles'
import {
  averagePrecisionScore,
  precisionRecallCurve,
  precisionScore,
  recallScore,
  rocAucScore,
} from 'omai-engine/metrics'
import { ndtr } from 'omai-engine/numerics/special'
import { keyFromPath } from 'omai-engine/random'
import { fromStorage, item, type Tensor, toFlat } from 'omai-engine/tensor'

/** The balanced ensembles the figure offers. */
export type BalancedMethod = 'balanced-forest' | 'balanced-bagging' | 'easy-ensemble' | 'rusboost'

/** The figure's settings. */
export interface EnsembleStudyInput {
  readonly method: BalancedMethod
  /** Trees, bags, AdaBoost members or boosting rounds. */
  readonly members: number
  /** Negatives per positive, n₀ / n₁. */
  readonly ratio: number
  /** Positives in the training sample, n₁. */
  readonly positives: number
  /** Mahalanobis distance between the two class means. */
  readonly separation: number
  /** The trees' minimum leaf size (forests and bagging). */
  readonly minLeaf: number
  readonly seed: number
}

/** Test-set summary of one model. */
export interface ModelSummary {
  readonly auroc: number
  readonly ap: number
  /** Recall and precision when predicting positive at P(minority) ≥ 0.5. */
  readonly recall: number
  readonly precision: number
  /** Mean predicted P(minority) over the test set, against the prevalence. */
  readonly meanProbability: number
  /** The precision-recall curve, thinned for drawing. */
  readonly curve: { readonly recall: number[]; readonly precision: number[] }
  /** P(minority) on the grid, rows bottom-up (row i at y = grid[i]). */
  readonly surface: number[][]
}

/** Everything the figure draws. */
export interface EnsembleStudy {
  readonly grid: number[]
  readonly train: { readonly x0: number[]; readonly y0: number[]; readonly x1: number[]; readonly y1: number[] }
  readonly plain: ModelSummary
  readonly balanced: ModelSummary
  readonly prevalence: number
  /** Bayes AUROC of the generator, Φ(Δ/√2). */
  readonly bayesAuroc: number
}

/** Half-width of the plotted square and the grid resolution. */
export const BOX = 4.5
const G = 41
/** Positives in the test sample; negatives follow from the ratio. */
const TEST_POSITIVES = 200

/** Two Gaussian classes, identity covariance, means Δ apart along x₁, n₀ negatives then n₁ positives. */
function twoClasses(seed: number, part: number, n0: number, n1: number, separation: number) {
  const g = gaussianClasses(keyFromPath(seed, 7, part), {
    means: [
      [-1, 0],
      [1, 0],
    ],
    separation,
    n: [n0, n1],
    shuffle: false,
  })
  return { x: Float64Array.from(toFlat(g.data.x)), y: Array.from(toFlat(g.data.y), Number) }
}

const rowsOf = (x: Float64Array) => fromStorage(x, [x.length / 2, 2], 'float64')

/** The positive-class column of an [n, 2] probability tensor. */
function positiveColumn(p: Tensor): number[] {
  const flat = toFlat(p)
  return Array.from({ length: flat.length / 2 }, (_, i) => flat[2 * i + 1])
}

function balancedEstimator(input: EnsembleStudyInput) {
  const { method, members, minLeaf } = input
  switch (method) {
    case 'balanced-forest':
      return balancedRandomForestClassifier({ nEstimators: members, minSamplesLeaf: minLeaf })
    case 'balanced-bagging':
      return balancedBaggingClassifier({ nEstimators: members })
    case 'easy-ensemble':
      return easyEnsembleClassifier({ nEstimators: members, estimator: adaBoostClassifier({ nEstimators: 10 }) })
    case 'rusboost':
      return rusBoostClassifier({ nEstimators: members })
  }
}

/** Every n-th point of a curve, keeping its last point, so that at most about `max` remain. */
function thin(xs: ArrayLike<number>, ys: ArrayLike<number>, max = 400) {
  const step = Math.max(1, Math.ceil(xs.length / max))
  const keep: number[] = []
  for (let i = 0; i < xs.length; i += step) keep.push(i)
  if (keep[keep.length - 1] !== xs.length - 1) keep.push(xs.length - 1)
  return { x: keep.map((i) => xs[i]), y: keep.map((i) => ys[i]) }
}

/**
 * Train the plain forest and the chosen balanced ensemble and summarise both.
 *
 * @param input - The settings.
 * @param progress - Called with the share of the work done.
 * @returns The grid, the training points and both models' summaries.
 */
export function ensembleStudy(
  input: EnsembleStudyInput,
  progress: (fraction: number) => void = () => {},
): EnsembleStudy {
  const { ratio, positives, separation, members, minLeaf, seed } = input
  const train = twoClasses(seed, 0, ratio * positives, positives, separation)
  const test = twoClasses(seed, 1, ratio * TEST_POSITIVES, TEST_POSITIVES, separation)
  const grid = Array.from({ length: G }, (_, i) => -BOX + (2 * BOX * i) / (G - 1))
  const gridRows = rowsOf(
    Float64Array.from({ length: G * G * 2 }, (_, k) => {
      const cell = k >> 1
      return k % 2 === 0 ? grid[cell % G] : grid[Math.floor(cell / G)]
    }),
  )

  const summarise = (fitted: { predictProba?: (x: Tensor) => Tensor }): ModelSummary => {
    if (!fitted.predictProba) throw new Error('ensembleStudy: the model gives no probabilities')
    const p = positiveColumn(fitted.predictProba(rowsOf(test.x)))
    const decided = p.map((v) => (v >= 0.5 ? 1 : 0))
    const pr = precisionRecallCurve(test.y, p)
    const curve = thin(toFlat(pr.recall), toFlat(pr.precision))
    const s = positiveColumn(fitted.predictProba(gridRows))
    return {
      auroc: rocAucScore(test.y, p).estimate.value,
      ap: averagePrecisionScore(test.y, p).estimate.value,
      recall: recallScore(test.y, decided, { posLabel: 1, zeroDivision: 0 }).estimate.value,
      precision: precisionScore(test.y, decided, { posLabel: 1, zeroDivision: 0 }).estimate.value,
      meanProbability: p.reduce((a, b) => a + b, 0) / p.length,
      curve: { recall: curve.x, precision: curve.y },
      surface: Array.from({ length: G }, (_, i) => s.slice(i * G, (i + 1) * G)),
    }
  }

  const data = { x: rowsOf(train.x), y: train.y }
  const plainFit = randomForestClassifier({ nEstimators: members, minSamplesLeaf: minLeaf }).fit(data, {
    key: keyFromPath(seed, 8, 0),
  })
  progress(0.3)
  const plain = summarise(plainFit)
  progress(0.5)
  const balancedFit = balancedEstimator(input).fit(data, { key: keyFromPath(seed, 8, 1) })
  progress(0.8)
  const balanced = summarise(balancedFit)
  progress(1)

  const pick = (label: number, axis: number) => train.y.flatMap((v, i) => (v === label ? [train.x[2 * i + axis]] : []))
  return {
    grid,
    train: { x0: pick(0, 0), y0: pick(0, 1), x1: pick(1, 0), y1: pick(1, 1) },
    plain,
    balanced,
    prevalence: 1 / (1 + ratio),
    bayesAuroc: item(ndtr(separation / Math.SQRT2)),
  }
}
