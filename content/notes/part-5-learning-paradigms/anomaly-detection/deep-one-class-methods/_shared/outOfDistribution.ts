/**
 * Out-of-distribution scores of a small classifier on two-dimensional data, composed from omai-engine calls.
 *
 * The in-distribution data are three Gaussian classes (omai `makeBlobs`). The classifier is a ReLU network
 * 2 → H → H → 3 (omai `mlp`, `Linear`) trained by Adam on the cross-entropy (omai `fit`, `crossEntropy`), with an
 * optional outlier-exposure term: the cross-entropy of the predictions on auxiliary outliers against the uniform
 * distribution over the classes (Hendrycks, Mazeika and Dietterich 2019). The features are the H activations of the
 * last hidden layer.
 *
 * `oodScores` stands in for a missing engine function (OMAI_ENGINE_GAPS.md, deep-one-class-methods-1). Every score is
 * oriented so that larger means "more likely out of distribution":
 *   msp          1 − max_k softmax_k(f(x))                          (Hendrycks and Gimpel 2017)
 *   energy       −log Σ_k exp f_k(x)                                (Liu et al. 2020)
 *   mahalanobis  min_k (h − μ_k)ᵀ Σ⁻¹ (h − μ_k), Σ shared, Ledoit-Wolf (Lee et al. 2018)
 *   knn          distance from h/‖h‖ to its k-th nearest normalised training feature (Sun et al. 2022)
 */
import { covarianceEstimator, squaredMahalanobis } from 'omai-engine/covariance'
import { xyClasses } from 'omai-engine/data'
import { makeBlobs } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { fit, Linear, loadState, mlp, type Params, ReLU, saveState, Sequential, type SavedState } from 'omai-engine/nn'
import { kNearest } from 'omai-engine/numerics/spatial'
import { adam } from 'omai-engine/optim'
import { keyFromPath, uniform } from 'omai-engine/random'
import { percentileOfScore } from 'omai-engine/stats'
import { add, logsumexp, mul, relu, softmax, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** Class centres of the in-distribution data. */
export const CENTRES: number[][] = [
  [-2, -1.2],
  [2, -1.2],
  [0, 2],
]
export const CLASSES = CENTRES.length
/** Standard deviation of every class along each axis. */
export const SD = 0.6
/** The plotted window and the box the auxiliary outliers are drawn from: [−BOX, BOX]². */
export const BOX = 6
/** Neighbours of the k-NN score. */
export const KNN_K = 10
/** Grid points along each axis of the score maps, and their coordinates on [−BOX, BOX]. */
export const MAP_GRID = 49
export const MAP_AXIS = Array.from({ length: MAP_GRID }, (_, i) => -BOX + (2 * BOX * i) / (MAP_GRID - 1))

export const SCORE_NAMES = ['msp', 'energy', 'mahalanobis', 'knn'] as const
export type ScoreName = (typeof SCORE_NAMES)[number]
export type Scores = Record<ScoreName, number[]>

export interface Labelled {
  readonly x: number[][]
  readonly y: number[]
}

/** n points per class from the three Gaussian classes; `part` separates training, held-out and other draws. */
export function classData(seed: number, part: number, perClass: number): Labelled {
  const g = makeBlobs(keyFromPath(seed, 'ood-classes', part), {
    centers: CENTRES,
    counts: CENTRES.map(() => perClass),
    sd: SD,
    shuffle: false,
  })
  const x = toArray(g.data.x) as number[][]
  const y = Array.from(toFlat(g.data.y), Number)
  return { x, y }
}

/** A Gaussian cluster of n out-of-distribution points about a centre, with standard deviation `sd`. */
export function oodCluster(seed: number, centre: readonly number[], n: number, sd: number): number[][] {
  const g = makeBlobs(keyFromPath(seed, 'ood-cluster'), { centers: [[0, 0]], counts: [n], sd: 1 })
  return (toArray(g.data.x) as number[][]).map((p) => [centre[0] + sd * p[0], centre[1] + sd * p[1]])
}

/** Auxiliary outliers for outlier exposure: uniform in the box, keeping those farther than `gap` from every training point. */
export function auxiliaryOutliers(seed: number, n: number, avoid: readonly number[][], gap: number): number[][] {
  const out: number[][] = []
  const g2 = gap * gap
  for (let round = 0; round < 20 && out.length < n; round++) {
    const u = toArray(
      uniform(keyFromPath(seed, 'ood-auxiliary', round), [4 * n, 2], { low: -BOX, high: BOX }),
    ) as number[][]
    for (const p of u) {
      if (out.length >= n) break
      if (avoid.every((a) => (a[0] - p[0]) ** 2 + (a[1] - p[1]) ** 2 > g2)) out.push(p)
    }
  }
  return out
}

/** The classifier: a trunk 2 → H → H, a ReLU (its output is the feature vector h) and a linear head H → 3. */
export function oodNetwork(hidden: number, seed: number) {
  const trunk = mlp([2, hidden, hidden], { activation: () => new ReLU(), key: keyFromPath(seed, 'ood-trunk') })
  const head = new Linear(hidden, CLASSES, { key: keyFromPath(seed, 'ood-head') })
  const model = new Sequential(trunk, new ReLU(), head)
  const features = (p: Params, x: Value): Value => relu(trunk.apply(p['0'] as Params, x))
  const logits = (p: Params, x: Value): Value => head.apply(p['2'] as Params, features(p, x))
  return { model, features, logits }
}

export interface TrainInput {
  readonly hidden: number
  readonly epochs: number
  readonly rate: number
  /** Weight λ of the outlier-exposure term; 0 trains on the classes alone. */
  readonly exposure: number
  readonly seed: number
}

export interface Trained {
  readonly state: SavedState
  readonly train: Labelled
  readonly auxiliary: number[][]
  readonly accuracy: number
  readonly loss: number
}

/** Trains the classifier full-batch with Adam, with the outlier-exposure term when `exposure` > 0. */
export function trainClassifier(input: TrainInput, progress?: (fraction: number) => void): Trained {
  const train = classData(input.seed, 0, 100)
  const auxiliary = input.exposure > 0 ? auxiliaryOutliers(input.seed, 300, train.x, 1.5) : []
  const net = oodNetwork(input.hidden, input.seed)
  const aux = auxiliary.length ? tensor(auxiliary) : null
  const flat = aux ? tensor(auxiliary.map(() => CENTRES.map(() => 1 / CLASSES))) : null
  let calls = 0
  const result = fit(net.model, xyClasses(train.x, train.y), {
    objective: (p, batch) => {
      calls++
      if (progress && calls % 25 === 0) progress(Math.min(1, calls / input.epochs))
      const ce = crossEntropy(net.logits(p, batch.x as Value), batch.y as Value)
      if (!aux || !flat) return ce
      return add(ce, mul(input.exposure, crossEntropy(net.logits(p, aux), flat)))
    },
    optimizer: adam({ learningRate: input.rate }),
    epochs: input.epochs,
    key: keyFromPath(input.seed, 'ood-fit'),
  })
  const logits = toArray(net.logits(result.params, tensor(train.x))) as number[][]
  const right = logits.filter((l, i) => l.indexOf(Math.max(...l)) === train.y[i]).length
  return {
    state: saveState(net.model),
    train,
    auxiliary,
    accuracy: right / train.x.length,
    loss: result.losses.at(-1) ?? NaN,
  }
}

/** The trained classifier back from its saved state. */
export function restore(hidden: number, state: SavedState) {
  const net = oodNetwork(hidden, 0)
  loadState(net.model, state)
  const params = net.model.params as Params
  return {
    logits: (x: number[][]) => toArray(net.logits(params, tensor(x))) as number[][],
    features: (x: number[][]) => toArray(net.features(params, tensor(x))) as number[][],
  }
}

/** What the feature scores compare against: class means, the shared precision and the normalised training features. */
export interface FeatureReference {
  readonly means: number[][]
  readonly precision: number[][]
  readonly bank: number[][]
}

const normalise = (h: number[]) => {
  const n = Math.hypot(...h)
  return n > 0 ? h.map((v) => v / n) : h
}

/** Class means and the Ledoit-Wolf shared covariance of the class-centred training features (Lee et al. 2018). */
export function featureReference(features: number[][], y: readonly number[]): FeatureReference {
  const d = features[0].length
  const means = CENTRES.map((_, k) => {
    const rows = features.filter((_, i) => y[i] === k)
    return Array.from({ length: d }, (_, j) => rows.reduce((s, r) => s + r[j], 0) / rows.length)
  })
  const centred = features.map((h, i) => h.map((v, j) => v - means[y[i]][j]))
  const cov = covarianceEstimator({ method: 'ledoit-wolf', assumeCentered: true }).fit({ x: centred })
  return { means, precision: cov.params.precision, bank: features.map(normalise) }
}

/**
 * The four out-of-distribution scores of inputs from their logits `[m, K]` and features `[m, H]`, larger meaning more
 * likely out of distribution. Stands in for a missing omai-engine `oodScores`.
 */
export function oodScores(logits: number[][], features: number[][], ref: FeatureReference, k = KNN_K): Scores {
  const lt = tensor(logits)
  const p = toArray(softmax(lt, -1)) as number[][]
  const lse = Array.from(toFlat(logsumexp(lt, -1)))
  const perClass = ref.means.map((mu) => squaredMahalanobis(features, mu, ref.precision))
  const near = kNearest(ref.bank, features.map(normalise), k)
  const dk = toArray(near.distances) as number[][]
  return {
    msp: p.map((row) => 1 - Math.max(...row)),
    energy: lse.map((v) => -v),
    mahalanobis: features.map((_, i) => Math.min(...perClass.map((d) => d[i]))),
    knn: dk.map((row) => row[k - 1]),
  }
}

/**
 * The share of reference scores at or below each value: a score read as its percentile among in-distribution data
 * (engine percentileOfScore, kind 'weak').
 */
export function percentiles(values: readonly number[], reference: readonly number[]): number[] {
  return values.map((v) => percentileOfScore(reference, v, { kind: 'weak' }) / 100)
}
