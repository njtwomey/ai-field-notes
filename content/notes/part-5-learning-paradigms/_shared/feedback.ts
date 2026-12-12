/**
 * One two-moons sample learnt under four kinds of feedback, for the learning-paradigms overview: every label
 * (supervised), a few labels and many unlabelled points (semi-supervised), some positives labelled and the rest
 * unlabelled (positive-unlabelled, a weak-supervision setting), and no labels (clustering). Every model is an omai-engine
 * estimator; this module draws the data, hides labels as each setting prescribes, fits the models and scores them on a
 * held-out sample of the same distribution. Each setting is its own function so a figure can recompute only the one
 * whose knob changed.
 */
import { kMeans, spectralClustering } from 'omai-engine/cluster'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { elkanNoto, kNeighboursClassifier, labelPropagation } from 'omai-engine/learn'
import { accuracyScore } from 'omai-engine/metrics'
import { keyFromPath, permutation, uniform } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** The plotting box. */
export const X_RANGE: [number, number] = [-1.6, 2.6]
export const Y_RANGE: [number, number] = [-1.1, 1.6]
/** The prediction grid: NX columns by NY rows, row 0 at the bottom (the order of omai's heatmap). */
export const NX = 43
export const NY = 28
export const GX = Array.from({ length: NX }, (_, i) => X_RANGE[0] + ((X_RANGE[1] - X_RANGE[0]) * i) / (NX - 1))
export const GY = Array.from({ length: NY }, (_, j) => Y_RANGE[0] + ((Y_RANGE[1] - Y_RANGE[0]) * j) / (NY - 1))
const GRID_ROWS = GY.flatMap((y) => GX.map((x) => [x, y]))

/** The training sample size and the held-out sample size. */
export const N_TRAIN = 200
export const N_TEST = 1000
/** Neighbours of the k-nearest-neighbour classifiers (supervised and the positive-unlabelled base). */
export const K_NEIGHBOURS = 15
/** Neighbours of the label-propagation graph and of the spectral-clustering graph. */
export const GRAPH_NEIGHBOURS = 10
/** The share of the rows Elkan and Noto hold out to estimate c. */
export const HOLDOUT = 0.25

export type Clusterer = 'spectral' | 'k-means'

/** A training sample and a held-out sample from the same moons distribution. */
export interface FeedbackSample {
  readonly rows: number[][]
  /** The true classes of the training rows. */
  readonly y: number[]
  readonly test: { readonly rows: number[][]; readonly y: number[] }
  readonly seed: number
}

/** Moons from omai's generator at uniform random angles. */
function moonsRows(seed: number, part: number, n: number, noise: number): { rows: number[][]; y: number[] } {
  const d = generate(moons, { knobs: { n, noise, spacing: 'random' }, key: keyFromPath(seed, part) }).data
  return { rows: toArray(d.x) as number[][], y: toFlat(d.y) }
}

/** The training sample (200 points) and the held-out sample (1000 points) for a noise level and seed. */
export function feedbackSample(noise: number, seed: number): FeedbackSample {
  const train = moonsRows(seed, 0, N_TRAIN, noise)
  return { ...train, test: moonsRows(seed, 1, N_TEST, noise), seed }
}

/** Column 1 of a two-column probability tensor. */
const positiveColumn = (p: Parameters<typeof toFlat>[0]): number[] => toFlat(p).filter((_, i) => i % 2 === 1)

/** The fraction of the held-out sample predicted correctly. */
const accuracy = (truth: number[], predicted: number[]): number => accuracyScore(truth, predicted).estimate.value

/** Supervised: a 15-nearest-neighbour classifier on every label. P(class 1) on the grid, held-out accuracy. */
export function supervisedSetting(d: FeedbackSample): { grid: number[]; accuracy: number } {
  const fit = kNeighboursClassifier({ nNeighbors: K_NEIGHBOURS }).fit({ x: d.rows, y: d.y })
  return {
    grid: positiveColumn(fit.predictProba(GRID_ROWS)),
    accuracy: accuracy(d.test.y, toFlat(fit.predict(d.test.rows))),
  }
}

/** The semi-supervised result. */
export interface SemiSupervisedResult {
  /** The rows that keep their label. */
  readonly labelled: number[]
  /** P(class 1) on the grid from label propagation. */
  readonly grid: number[]
  /** Label propagation over all 200 inputs. */
  readonly accuracy: number
  /** The nearest labelled point alone, ignoring the unlabelled inputs. */
  readonly labelledOnly: number
}

/**
 * Semi-supervised: `labelled` rows keep their label (half from each class, the first of each class in a random order),
 * the rest are unlabelled. Label propagation on a 10-nearest-neighbour graph over all rows, beside a 1-nearest-neighbour
 * classifier fitted to the labelled rows alone.
 */
export function semiSupervisedSetting(d: FeedbackSample, labelled: number): SemiSupervisedResult {
  const order = Array.from(permutation(keyFromPath(d.seed, 2), d.rows.length).data)
  const perClass = [Math.ceil(labelled / 2), Math.floor(labelled / 2)]
  const kept = [0, 1].flatMap((c) => order.filter((i) => d.y[i] === c).slice(0, perClass[c]))
  const partial = d.y.map((v, i) => (kept.includes(i) ? v : -1))
  const propagated = labelPropagation({ kernel: 'knn', nNeighbors: GRAPH_NEIGHBOURS }).fit({ x: d.rows, y: partial })
  const alone = kNeighboursClassifier({ nNeighbors: 1 }).fit({
    x: kept.map((i) => d.rows[i] ?? [0, 0]),
    y: kept.map((i) => d.y[i] ?? 0),
  })
  return {
    labelled: kept,
    grid: positiveColumn(propagated.predictProba(GRID_ROWS)),
    accuracy: accuracy(d.test.y, toFlat(propagated.predict(d.test.rows))),
    labelledOnly: accuracy(d.test.y, toFlat(alone.predict(d.test.rows))),
  }
}

/** The positive-unlabelled result. */
export interface PositiveUnlabelledResult {
  /** The positives that keep their label. */
  readonly labelled: number[]
  /** P(class 1 | x) = min(1, g(x) / c) on the grid; null when there is no estimate of c. */
  readonly grid: number[] | null
  /** Elkan and Noto, cut at 1/2. */
  readonly accuracy: number
  /** The labelled-versus-unlabelled classifier g cut at 1/2, as if every unlabelled point were negative. */
  readonly naive: number
  /** The estimated c = P(labelled | positive) and class prior. */
  readonly labelFrequency: number
  readonly prior: number
}

/**
 * Positive-unlabelled: each class-1 row keeps its label with probability `labelFrequency` (c), completely at random;
 * every other row is unlabelled. Elkan and Noto's correction on a 15-nearest-neighbour classifier g of labelled versus
 * unlabelled, with c estimated on a held-out quarter of the rows, beside g read directly as the class. With no labelled
 * positive among the held-out rows there is no estimate of c, and the corrected fields are NaN.
 */
export function positiveUnlabelledSetting(d: FeedbackSample, labelFrequency: number): PositiveUnlabelledResult {
  const coins = Array.from(uniform(keyFromPath(d.seed, 3), [d.rows.length]).data)
  const s = d.y.map((v, i) => (v === 1 && (coins[i] ?? 1) < labelFrequency ? 1 : 0))
  const labelled = s.flatMap((v, i) => (v === 1 ? [i] : []))
  const base = kNeighboursClassifier({ nNeighbors: K_NEIGHBOURS })
  const naive = accuracy(d.test.y, toFlat(base.fit({ x: d.rows, y: s }).predict(d.test.rows)))
  try {
    const fit = elkanNoto(base, { holdout: HOLDOUT }).fit({ x: d.rows, y: s }, { key: keyFromPath(d.seed, 4) })
    return {
      labelled,
      grid: positiveColumn(fit.predictProba(GRID_ROWS)),
      accuracy: accuracy(d.test.y, toFlat(fit.predict(d.test.rows))),
      naive,
      labelFrequency: fit.labelFrequency,
      prior: fit.prior,
    }
  } catch {
    return { labelled, grid: null, accuracy: NaN, naive, labelFrequency: NaN, prior: NaN }
  }
}

/** The clustering result. */
export interface ClusterResult {
  readonly labels: number[]
  /** The cluster index on the grid. */
  readonly grid: number[]
  /** The share of held-out points whose cluster matches their class under the better of the two namings. */
  readonly agreement: number
}

/**
 * No labels: two clusters, by spectral clustering on a 10-nearest-neighbour graph or by k-means (four starts). New
 * points take the cluster of their nearest training point (spectral) or nearest centre (k-means).
 */
export function clusterSetting(d: FeedbackSample, clusterer: Clusterer): ClusterResult {
  const key = keyFromPath(d.seed, 5)
  const fit =
    clusterer === 'spectral'
      ? spectralClustering
          .with({ nClusters: 2, affinity: 'nearest_neighbors', nNeighbors: GRAPH_NEIGHBOURS })
          .fit({ x: d.rows }, { key })
      : kMeans.with({ nClusters: 2, nInit: 4 }).fit({ x: d.rows }, { key })
  const agree = accuracy(d.test.y, toFlat(fit.predict(d.test.rows)))
  return {
    labels: toFlat(fit.predict(d.rows)),
    grid: toFlat(fit.predict(GRID_ROWS)),
    agreement: Math.max(agree, 1 - agree),
  }
}
