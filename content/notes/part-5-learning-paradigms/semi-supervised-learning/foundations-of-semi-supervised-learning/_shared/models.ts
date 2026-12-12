/**
 * Shared figure helpers for the foundations-of-semi-supervised-learning notes, composed from omai-engine calls: a
 * prediction grid, the Gaussian k-nearest-neighbour affinity of label propagation and its exact harmonic solution
 * (`harmonicLabels`), the out-of-sample extension of the harmonic scores (a Gaussian-weighted average of the
 * nearest training points' scores, Delalleau et al. 2005), and fixed random Fourier features for a smooth nonlinear
 * logistic classifier.
 */
import { randomFourierFeatures, rbfKernel } from 'omai-engine/kernels'
import { selfTrainingAlgorithm, harmonicLabels } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { kNearest } from 'omai-engine/numerics/spatial'
import { keyFromPath } from 'omai-engine/random'
import { runAlgorithm } from 'omai-engine/trace'
import {
  div,
  argmax,
  exp,
  expandDims,
  matmul,
  oneHot,
  transpose,
  linspace,
  min,
  mul,
  reshape,
  square,
  sub,
  sum,
  take,
  tensor,
  toArray,
  toFlat,
  type Tensor,
  type TensorLike,
} from 'omai-engine/tensor'

/** A rectangular grid of prediction points: the axis values and the points row by row (y outer, x inner). */
export function predictionGrid(
  xRange: readonly [number, number],
  yRange: readonly [number, number],
  nx: number,
  ny: number,
): { gx: number[]; gy: number[]; rows: number[][]; points: Tensor } {
  const gx = toFlat(linspace(xRange[0], xRange[1], nx))
  const gy = toFlat(linspace(yRange[0], yRange[1], ny))
  const rows = gy.flatMap((y) => gx.map((x) => [x, y]))
  return { gx, gy, rows, points: tensor(rows) }
}

/** P(class 1) − ½ on a grid from row-major two-class probabilities, as rows of a field. */
export function centredField(probs: ArrayLike<number>, nx: number, ny: number): number[][] {
  return Array.from({ length: ny }, (_, r) => Array.from({ length: nx }, (_, c) => probs[2 * (r * nx + c) + 1] - 0.5))
}

/**
 * The affinity exp(−γ‖xᵢ − xⱼ‖²) restricted to the symmetrised k-nearest-neighbour graph (an edge where either point is
 * among the other's k nearest), with a zero diagonal.
 */
export function pointAffinity(rows: number[][], gamma: number, neighbours: number): number[][] {
  const n = rows.length
  const k = Math.min(neighbours, n - 1)
  const near = kNearest(rows, rows, k, { excludeSelf: true })
  const idx = toArray(near.indices) as number[][]
  const dist = toArray(near.distances) as number[][]
  const W = Array.from({ length: n }, () => new Array<number>(n).fill(0))
  idx.forEach((row, i) =>
    row.forEach((j, r) => {
      const w = Math.exp(-gamma * dist[i][r] ** 2)
      W[i][j] = w
      W[j][i] = w
    }),
  )
  return W
}

/**
 * Two-class scores of harmonic label propagation (omai `harmonicLabels`) on an affinity, as rows [P(0), P(1)]; an
 * unlabelled point no label reaches keeps [0, 0].
 */
export function harmonicScores(W: number[][], labels: readonly number[]): number[][] {
  const scores = toArray(harmonicLabels(W, [...labels]).scores) as number[][]
  return scores.map((r) => [r[0] ?? 0, r[1] ?? 0])
}

/**
 * The inductive extension of node scores to new points: at each query the average of the scores of its k nearest
 * training points, weighted by exp(−γ‖x − xⱼ‖²) (the Nadaraya-Watson rule of Delalleau, Bengio and Le Roux, 2005).
 */
export function harmonicExtension(
  rows: number[][],
  scores: number[][],
  queries: TensorLike,
  gamma: number,
  neighbours: number,
): number[][] {
  const k = Math.min(neighbours, rows.length)
  const near = kNearest(rows, queries, k)
  const d2 = square(near.distances)
  // Shifted by the nearest distance, so a far query does not underflow to 0 / 0.
  const w = exp(mul(sub(d2, min(d2, 1, true)), -gamma))
  const [m] = d2.shape
  const C = scores[0]?.length ?? 2
  const F = reshape(take(tensor(scores), reshape(near.indices, [-1]), 0), [m ?? 0, k, C])
  return toArray(div(sum(mul(expandDims(w, -1), F), 1), sum(w, 1, true))) as number[][]
}

/**
 * A fixed draw of D random Fourier features of the squared-exponential kernel with the given lengthscale (omai
 * `randomFourierFeatures`): a logistic regression on them is a smooth nonlinear classifier, in effect a
 * one-hidden-layer network whose first layer is frozen at random weights.
 */
export function fourierFeatures(components: number, lengthScale: number, seed: number, dim = 2) {
  return randomFourierFeatures({
    inputDim: dim,
    nComponents: components,
    kernel: rbfKernel({ lengthScale }),
    key: keyFromPath(0, 'random-features', seed),
  })
}

/**
 * Cluster-then-label: each mixture component takes the class with the most responsibility mass among the labelled
 * points (−1 when no labelled point touches it), and a point's class probabilities are its responsibilities summed per
 * class and renormalised (uniform when its mass lies only on unnamed components).
 *
 * @param onData The responsibilities of the training points, n × K.
 * @param labels The class of each training point, −1 for unlabelled.
 * @param queries The responsibilities of the points to classify, m × K.
 * @param classes The number of classes C.
 * @returns Row-major m × C probabilities.
 */
export function clusterThenLabel(
  onData: number[][],
  labels: readonly number[],
  queries: number[][],
  classes: number,
): Float64Array {
  const given = labels.flatMap((c, i) => (c >= 0 ? [i] : []))
  const R = tensor(given.map((i) => onData[i]))
  const Y = oneHot(
    tensor(
      given.map((i) => labels[i]),
      { dtype: 'int32' },
    ),
    classes,
  )
  const mass = toArray(matmul(transpose(R), Y)) as number[][]
  const named = toFlat(argmax(tensor(mass), 1)).map((c, k) => (mass[k][c] > 0 ? c : -1))
  const M = tensor(named.map((c) => Array.from({ length: classes }, (_, j) => (c === j ? 1 : 0))))
  const perClass = toArray(matmul(tensor(queries), M)) as number[][]
  return Float64Array.from(
    perClass.flatMap((row) => {
      const total = row.reduce((a, b) => a + b, 0)
      return row.map((v) => (total > 0 ? v / total : 1 / classes))
    }),
  )
}

/**
 * Self-training (omai `selfTrainingAlgorithm`) of an L2-penalised logistic regression (`linearModel`, binomial) on
 * fixed random Fourier features: each round adds the `perClass` most confident unlabelled points of each predicted
 * class, which keep their labels; after `rounds` rounds the final model's P(class 1) on the training points and on
 * the queries.
 *
 * @returns Row-major two-class probabilities on the training points and on the queries.
 */
export function selfTrainedLogistic(
  features: ReturnType<typeof fourierFeatures>,
  rows: number[][],
  labels: readonly number[],
  queries: number[][],
  options: { l2: number; perClass: number; rounds: number },
): { data: Float64Array; grid: Float64Array } {
  const base = linearModel({ family: 'binomial', alpha: options.l2 })
  const z = features.transform(rows)
  const alg = selfTrainingAlgorithm(
    { x: z, y: [...labels] },
    { base, criterion: 'k_best_per_class', threshold: 0.5, kBest: options.perClass, maxIter: options.rounds },
  )
  const { state } = runAlgorithm(alg, { maxSteps: options.rounds + 1, key: keyFromPath(0, 'self-training') })
  const model = base.revive(state.model)
  const proba = (x: TensorLike) => {
    if (!model.predictProba) throw new Error('selfTrainedLogistic: the base classifier gives no probabilities')
    return Float64Array.from(toFlat(model.predictProba(x)))
  }
  return { data: proba(z), grid: proba(features.transform(queries)) }
}
