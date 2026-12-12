/**
 * The study behind the PretrainFineTuneDistil figure: four ways to use a few labels and many unlabelled points, run
 * on one point cloud for several label counts. (1) Supervised: a random-feature logistic regression on the labelled
 * points. (2) Semi-supervised from scratch: self-training of the same model. (3) Pretrain and fine-tune: a
 * representation learned from all inputs without labels (Laplacian eigenmaps, the spectral embedding that the spectral
 * contrastive loss recovers on an augmentation graph), then a logistic head trained on the labelled points. (4)
 * Distil: the fine-tuned teacher labels every unlabelled point and a fresh random-feature logistic student is trained on
 * those labels, so it predicts new inputs without the transductive embedding.
 */
import { generate, semiSupervisedSplit, xyClasses } from 'omai-engine/data'
import { circles, moons } from 'omai-engine/datasets'
import { type Estimator, type Fitted, selfTrainingAlgorithm } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { spectralEmbedding } from 'omai-engine/manifold'
import { accuracyScore } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { mean, std, toArray, toFlat } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'
import { randomFeatureLogistic } from '../_shared/models'

export const POINTS = 200
export const TEST_POINTS = 400
export const LABEL_COUNTS = [1, 2, 4, 8, 16]
export const REPEATS = 4
export const EMBEDDING_DIMS = 2
export const SELF_TRAINING_ROUNDS = 3

export type Problem = 'moons' | 'circles' | 'across'

/**
 * A labelled point cloud from the keys at `path` below seed 0: moons, circles, or two blobs whose class cuts across
 * both of them, as plain rows and labels.
 */
export function pointCloud(
  problem: Problem,
  path: readonly (string | number)[],
  n: number,
): { rows: number[][]; y: number[] } {
  const key = keyFromPath(0, ...path)
  const cloud = (rows: number[][], y: number[]) => ({ rows, y })
  if (problem === 'moons') {
    const d = generate(moons, { knobs: { n, noise: 0.1 }, key }).data
    return cloud(toArray(d.x) as number[][], toFlat(d.y))
  }
  if (problem === 'circles') {
    const d = generate(circles, { knobs: { n, noise: 0.06, factor: 0.5 }, key }).data
    return cloud(toArray(d.x) as number[][], toFlat(d.y))
  }
  // Two round blobs at x₁ = ±2.5; the class is the sign of x₂, so every cluster holds both classes.
  const z = toArray(new Generator(keyFromPath(0, ...path, 'points')).normal([n, 2])) as number[][]
  const rows = z.map(([a, b], i) => [(i % 2 === 0 ? -2.5 : 2.5) + 0.8 * a, 0.8 * b])
  return cloud(
    rows,
    rows.map(([, b]) => (b > 0 ? 1 : 0)),
  )
}

/**
 * The Laplacian-eigenmap embedding of the rows (scikit-learn's SpectralEmbedding, whose neighbour count includes the
 * point itself, so k + 1), each coordinate signed so that its largest-magnitude entry is positive and standardised.
 */
function pretrainedEmbedding(rows: number[][], neighbours: number): number[][] {
  const raw = spectralEmbedding({ nComponents: EMBEDDING_DIMS, nNeighbors: neighbours + 1 }).fit({ x: rows }).params
    .embedding
  const sign = raw[0].map((_, j) => {
    const top = raw.reduce((best, r) => (Math.abs(r[j]) > Math.abs(best) ? r[j] : best), 0)
    return top < 0 ? -1 : 1
  })
  const signed = raw.map((r) => r.map((v, j) => sign[j] * v))
  // Standardise each coordinate, so that the head's L2 penalty means the same on every axis.
  const mu = toFlat(mean(signed, 0))
  const sd = toFlat(std(signed, 0))
  return signed.map((r) => r.map((v, j) => (v - mu[j]) / sd[j]))
}

const STUDENT = randomFeatureLogistic({ components: 40, lengthscale: 0.6, l2: 0.01, seed: 1 })
const SUPERVISED = randomFeatureLogistic({ components: 40, lengthscale: 0.6, l2: 0.01, seed: 1 })
/** The penalty of the logistic head, on the summed log loss. */
const HEAD_L2 = 0.01

const pickRows = <T>(xs: readonly T[], idx: readonly number[]): T[] => idx.map((i) => xs[i])

/** P(class 1) of every row of x under a fitted two-class model. */
function positiveOf(fitted: Fitted, x: number[][]): number[] {
  if (!fitted.predictProba) throw new Error('pretraining-study: the classifier gives no probabilities')
  return (toArray(fitted.predictProba(x)) as number[][]).map((r) => r[1])
}

/** P(class 1) of every row of x after fitting the model to `train`. */
const positive = (model: Estimator, train: { x: number[][]; y: number[] }, x: number[][]): number[] =>
  positiveOf(model.fit(train), x)

/** The share of the rows `idx` (all rows when omitted) whose predicted class matches y. */
function accuracyOn(p1: readonly number[], y: readonly number[], idx?: readonly number[]): number {
  const rows = idx ?? y.map((_, i) => i)
  return accuracyScore(
    pickRows(y, rows),
    rows.map((i) => (p1[i] > 0.5 ? 1 : 0)),
  ).estimate.value
}

/** Mean accuracy per label count of the four pipelines. */
export interface StudyRow {
  supervised: number
  selfTraining: number
  fineTuned: number
  distilled: number
  /** The distilled student on fresh test points (the teacher's embedding cannot embed them). */
  distilledTest: number
}

/** The study's result: one row per label count, and the pretrained embedding of every point with its class. */
export interface Study {
  rows: StudyRow[]
  embedding: number[][]
  y: number[]
}

/** Run the study (a second or two). Accuracies are on the unlabelled points unless named otherwise. */
export function runStudy(problem: Problem, seed: number): Study {
  const data = pointCloud(problem, [seed, 'data'], POINTS)
  const test = pointCloud(problem, [seed, 'test'], TEST_POINTS)
  // Pretraining sees all inputs and no labels.
  const z = pretrainedEmbedding(data.rows, 10)
  const rows = LABEL_COUNTS.map((m) => {
    const sums = { supervised: 0, selfTraining: 0, fineTuned: 0, distilled: 0, distilledTest: 0 }
    for (let r = 0; r < REPEATS; r++) {
      const split = semiSupervisedSplit(xyClasses(data.rows, data.y), {
        labelled: 2 * m,
        stratify: true,
        key: keyFromPath(0, seed, 'split', m, r),
      })
      const L = [...split.labelledIndices].sort((a, b) => a - b)
      const U = [...split.unlabelledIndices].sort((a, b) => a - b)
      const labels = data.y.map(() => -1)
      for (const i of L) labels[i] = data.y[i]
      const yL = pickRows(data.y, L)
      const train = { x: pickRows(data.rows, L), y: yL }
      sums.supervised += accuracyOn(positive(SUPERVISED, train, data.rows), data.y, U)
      // Self-training: the confident predictions (top probability above 0.9) become labels, for three rounds.
      const st = runAlgorithm(
        selfTrainingAlgorithm(
          { x: data.rows, y: labels },
          { base: SUPERVISED, criterion: 'threshold', threshold: 0.9, kBest: 10, maxIter: SELF_TRAINING_ROUNDS },
        ),
        { maxSteps: SELF_TRAINING_ROUNDS, key: keyFromPath(0, seed, 'self-training', m, r) },
      ).state
      const selfTrained = positiveOf(SUPERVISED.revive(st.model), data.rows)
      sums.selfTraining += accuracyOn(selfTrained, data.y, U)
      // Fine-tune: a logistic head on the frozen embedding of the labelled points. An L2 penalty λ on the summed log
      // loss is alpha = λ / n on the mean.
      const head = linearModel({ family: 'binomial', alpha: HEAD_L2 / L.length }).fit({ x: pickRows(z, L), y: yL })
      const teacher = toFlat(head.predict(z))
      sums.fineTuned += accuracyOn(teacher, data.y, U)
      // Distil: the teacher's hard labels on every point train a student on the raw inputs.
      const taught = Array.from({ length: POINTS }, (_, i) => (labels[i] >= 0 ? labels[i] : teacher[i] > 0.5 ? 1 : 0))
      const studentTrain = { x: data.rows, y: taught }
      sums.distilled += accuracyOn(positive(STUDENT, studentTrain, data.rows), data.y, U)
      sums.distilledTest += accuracyOn(positive(STUDENT, studentTrain, test.rows), test.y)
    }
    return {
      supervised: sums.supervised / REPEATS,
      selfTraining: sums.selfTraining / REPEATS,
      fineTuned: sums.fineTuned / REPEATS,
      distilled: sums.distilled / REPEATS,
      distilledTest: sums.distilledTest / REPEATS,
    }
  })
  return { rows, embedding: z, y: data.y }
}
