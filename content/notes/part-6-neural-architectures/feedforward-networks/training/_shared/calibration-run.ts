/**
 * The calibration study of the label-smoothing note, composed from engine calls: three isotropic Gaussian blobs on a
 * triangle (`blobs`, polygon layout), a small training set and a large test set; the same multilayer perceptron
 * (`mlp`) trained twice by `fit` with full-batch Adam on the cross-entropy, once with one-hot targets and once with
 * smoothed targets (`crossEntropy` with `labelSmoothing`); and, for each, the test accuracy, the mean top-label
 * confidence, the expected calibration error (`expectedCalibrationError`, 10 bins), the test negative log-likelihood
 * and the reliability diagram of the top-label confidence (`calibrationCurve` of hits against confidences).
 */
import { generate, xy } from 'omai-engine/data'
import { blobs } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { calibrationCurve, expectedCalibrationError } from 'omai-engine/metrics'
import { fit, mlp } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath } from 'omai-engine/random'
import { softmax, toFlat, type Value } from 'omai-engine/tensor'

export interface CalibrationInput {
  /** The smoothing ε of the second run. */
  readonly epsilon: number
  readonly epochs: number
  readonly learningRate: number
  /** Training points, split evenly over the three classes. */
  readonly nTrain: number
  readonly seed: number
}

export interface CalibrationResult {
  readonly accuracy: number
  /** Mean top-label probability on the test set. */
  readonly confidence: number
  readonly ece: number
  /** Mean negative log-likelihood of the test labels, in nats. */
  readonly nll: number
  /** Reliability diagram: mean confidence and accuracy of each non-empty bin, and its count. */
  readonly binConfidence: number[]
  readonly binAccuracy: number[]
  readonly binCount: number[]
  /** Top-label confidence of every test point. */
  readonly confidences: number[]
}

export interface CalibrationStudy {
  readonly plain: CalibrationResult
  readonly smoothed: CalibrationResult
  readonly nTest: number
}

const CLASSES = 3
const WIDTH = 64
const N_TEST = 3000
const BINS = 10

/** Train the two networks and score them on the test set. */
export function calibrationStudy(input: CalibrationInput, progress: (f: number) => void = () => {}): CalibrationStudy {
  const root = keyFromPath(0, 4100, input.seed)
  const sample = (n: number, part: number) =>
    generate(blobs, {
      knobs: { n, centers: CLASSES, layout: 'polygon', separation: 2.5, clusterStd: 1 },
      key: foldIn(root, part),
    }).data
  const train = sample(input.nTrain, 0)
  const test = sample(N_TEST, 1)
  const labels = Array.from(toFlat(test.y), Number)

  const run = (epsilon: number, part: number): CalibrationResult => {
    const model = mlp([2, WIDTH, WIDTH, CLASSES], { key: foldIn(root, 10 + part) })
    fit(model, xy(train.x, train.y), {
      loss: (logits, y) => crossEntropy(logits, y, { labelSmoothing: epsilon }),
      optimizer: adam({ learningRate: input.learningRate }),
      epochs: input.epochs,
      key: foldIn(root, 20 + part),
    })
    const probs = softmax(model.forward(test.x) as Value, -1)
    const p = toFlat(probs)
    const confidences: number[] = []
    const hits: number[] = []
    let nll = 0
    for (let i = 0; i < labels.length; i++) {
      let best = 0
      for (let j = 1; j < CLASSES; j++) if (Number(p[i * CLASSES + j]) > Number(p[i * CLASSES + best])) best = j
      confidences.push(Number(p[i * CLASSES + best]))
      hits.push(best === labels[i] ? 1 : 0)
      nll -= Math.log(Math.max(Number(p[i * CLASSES + (labels[i] ?? 0)]), 1e-300))
    }
    const curve = calibrationCurve(hits, confidences, { nBins: BINS })
    return {
      accuracy: hits.reduce((a, b) => a + b, 0) / hits.length,
      confidence: confidences.reduce((a, b) => a + b, 0) / confidences.length,
      ece: Number(expectedCalibrationError(test.y, probs, { nBins: BINS }).estimate.value),
      nll: nll / labels.length,
      binConfidence: Array.from(toFlat(curve.probPred), Number),
      binAccuracy: Array.from(toFlat(curve.probTrue), Number),
      binCount: Array.from(toFlat(curve.counts), Number),
      confidences,
    }
  }
  const plain = run(0, 0)
  progress(0.5)
  const smoothed = run(input.epsilon, 1)
  progress(1)
  return { plain, smoothed, nTest: N_TEST }
}
