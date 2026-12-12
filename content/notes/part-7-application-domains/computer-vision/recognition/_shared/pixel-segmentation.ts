/**
 * The semantic-segmentation figure's experiment: a small network trained in the page to label every pixel of the
 * engine's `shapes` images (background, circle, square, triangle), with per-pixel cross-entropy, plain or weighted by
 * inverse class frequency. The data is `shapes` from omai-engine/datasets, the networks are omai-engine layers, the
 * training is `fit` with readouts of the test predictions, and the scores are `accuracyScore` and `meanIou` from
 * omai-engine/metrics; this file fixes the recipe. Training runs in the note's stage worker
 * (semantic-segmentation/segmentation.stage.ts).
 */
import { generate, xy } from 'omai-engine/data'
import { shapes } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { accuracyScore, meanIou } from 'omai-engine/metrics'
import { Conv2d, fit, MaxPool2d, type Module, receptiveFieldOf, ReLU, Sequential, Upsample } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { argmax, fromStorage, toFlat, transpose, type Value } from 'omai-engine/tensor'

/** Image side in pixels. */
export const SIDE = 16
/** Training and test images, and the minibatch size. */
export const TRAIN = 160
export const TEST = 40
export const BATCH = 10
/** Hidden channels of every network. */
export const WIDTH = 8
/** The pixel classes of `shapes` masks, in label order. */
export const CLASSES = ['background', 'circle', 'square', 'triangle'] as const
const K = CLASSES.length
/** The test images the figure draws. */
export const SHOWN = [0, 1, 2] as const

/** The networks compared: 1 × 1 convolutions only, dilated 3 × 3 convolutions at full resolution, or pool and upsample. */
export type SegModel = 'pixel' | 'dilated' | 'pooled'

/** What a training run is given. */
export type SegSetup = {
  model: SegModel
  weighted: boolean
  steps: number
  learningRate: number
  seed: number
}

/** A finished run: the minibatch losses, and at each checkpoint the test scores and the predicted maps of SHOWN. */
export type SegRun = {
  setup: string
  losses: number[]
  steps: number[]
  pixelAccuracy: number[]
  meanIou: number[]
  /** IoU of each class at each checkpoint (NaN for a class absent from prediction and truth). */
  classIou: number[][]
  /** Predicted label maps of the SHOWN images at each checkpoint, SIDE × SIDE values each, row 0 at the top. */
  predictions: number[][][]
}

/** The images and masks: `shapes` with two shapes per image, the first TRAIN for training and the last TEST for test. */
export function segmentationData(seed: number) {
  const { data } = generate(shapes, {
    knobs: { n: TRAIN + TEST, size: SIDE, perImage: 2, noise: 0.05 },
    key: keyFromPath(seed, 0),
  })
  if (!data.masks) throw new Error('shapes returned no masks')
  const pixels = Float64Array.from(toFlat(data.images))
  const masks = Int32Array.from(toFlat(data.masks))
  const hw = SIDE * SIDE
  return {
    xTrain: fromStorage(Float64Array.from(pixels.subarray(0, TRAIN * hw)), [TRAIN, 1, SIDE, SIDE], 'float64'),
    yTrain: masks.slice(0, TRAIN * hw),
    xTest: fromStorage(Float64Array.from(pixels.subarray(TRAIN * hw)), [TEST, 1, SIDE, SIDE], 'float64'),
    yTest: masks.slice(TRAIN * hw),
    testImages: Float64Array.from(pixels.subarray(TRAIN * hw)),
  }
}

/** The network of a setup, every layer initialised from keys of `seed`. Each ends in K class scores per pixel. */
export function segmentationNet(model: SegModel, seed: number): Sequential {
  const key = (i: number) => keyFromPath(seed, 1, i)
  const W = WIDTH
  if (model === 'pixel')
    return new Sequential(
      new Conv2d(1, W, 1, { key: key(0) }),
      new ReLU(),
      new Conv2d(W, W, 1, { key: key(1) }),
      new ReLU(),
      new Conv2d(W, K, 1, { key: key(2) }),
    )
  if (model === 'dilated')
    return new Sequential(
      new Conv2d(1, W, 3, { padding: 1, key: key(0) }),
      new ReLU(),
      new Conv2d(W, W, 3, { padding: 2, dilation: 2, key: key(1) }),
      new ReLU(),
      new Conv2d(W, W, 3, { padding: 4, dilation: 4, key: key(2) }),
      new ReLU(),
      new Conv2d(W, K, 1, { key: key(3) }),
    )
  return new Sequential(
    new Conv2d(1, W, 3, { padding: 1, key: key(0) }),
    new ReLU(),
    new MaxPool2d(2),
    new Conv2d(W, 2 * W, 3, { padding: 1, key: key(1) }),
    new ReLU(),
    new MaxPool2d(2),
    new Conv2d(2 * W, 4 * W, 3, { padding: 1, key: key(2) }),
    new ReLU(),
    new Conv2d(4 * W, K, 1, { key: key(3) }),
    new Upsample({ scaleFactor: 4, mode: 'bilinear' }),
  )
}

/** The theoretical receptive field of a network, in pixels per side (the final upsampling is left out). */
export function receptiveFieldSide(model: SegModel): number {
  const net = segmentationNet(model, 0)
  const layers = model === 'pooled' ? new Sequential(...(net.layers as Module[]).slice(0, -1)) : net
  return receptiveFieldOf(layers).at(-1)?.size[0] ?? 1
}

/** Inverse-frequency class weights n / (K n_c) of the training pixels. */
export function inverseFrequencyWeights(labels: Int32Array): number[] {
  const counts = Array.from({ length: K }, () => 0)
  for (const c of labels) counts[c]++
  return counts.map((n) => (n > 0 ? labels.length / (K * n) : 0))
}

/** Checkpoints of a run of `steps` steps: step 0, every 10 steps (or every steps / 40 for long runs), and the last. */
export function checkpoints(steps: number): number[] {
  const every = Math.max(10, Math.ceil(steps / 40))
  const at = Array.from({ length: Math.floor(steps / every) + 1 }, (_, i) => i * every)
  return at[at.length - 1] === steps ? at : [...at, steps]
}

/** Adam on per-pixel cross-entropy (optionally class-weighted), with the test predictions read at the checkpoints. */
export function trainSegmentation(setup: SegSetup, onStep?: (step: number) => void): SegRun {
  const data = segmentationData(setup.seed)
  const net = segmentationNet(setup.model, setup.seed)
  const weights = setup.weighted ? inverseFrequencyWeights(data.yTrain) : undefined
  const targets = fromStorage(data.yTrain, [TRAIN, SIDE, SIDE], 'int32')
  const at = checkpoints(setup.steps)
  const result = fit(net, xy(data.xTrain, targets), {
    // The network's scores are [n, K, H, W]; cross-entropy takes classes last.
    loss: (scores, target) =>
      crossEntropy(transpose(scores, [0, 2, 3, 1]), target, weights ? { classWeight: weights } : {}),
    phases: [{ optimizer: adam({ learningRate: setup.learningRate }), steps: setup.steps }],
    batchSize: BATCH,
    key: keyFromPath(setup.seed, 2),
    readouts: { labels: { at, read: (params) => argmax(net.apply(params, data.xTest) as Value, 1) } },
    callbacks: onStep ? [{ name: 'progress', onBatchEnd: (ctx) => onStep(ctx.step) }] : [],
  })
  const truth = Array.from(data.yTest)
  const hw = SIDE * SIDE
  const run: SegRun = {
    setup: JSON.stringify(setup),
    losses: [...result.losses],
    steps: [],
    pixelAccuracy: [],
    meanIou: [],
    classIou: [],
    predictions: [],
  }
  for (const record of result.readouts.labels ?? []) {
    const labels = Array.from(toFlat(record.value as Value), Number)
    const iou = meanIou(labels, truth, { numClasses: K })
    run.steps.push(record.step)
    run.pixelAccuracy.push(accuracyScore(truth, labels).estimate.value)
    run.meanIou.push(iou.estimate.value)
    run.classIou.push(CLASSES.map((_, c) => iou.breakdown?.[String(c)] ?? NaN))
    run.predictions.push(SHOWN.map((i) => labels.slice(i * hw, (i + 1) * hw)))
  }
  return run
}
