/**
 * The batch-normalisation study of the batch-normalisation note, composed from engine calls: two spirals (`generate`,
 * `spirals`), a network of two hidden layers with batch normalisation (`Linear`, `BatchNorm1d`, `ReLU` in a
 * `Sequential`) trained by `fit` with Adam on minibatches of a chosen size, whose running statistics `fit` carries
 * as buffers. After training the study takes the test set in random batches (`permutation`, `take`) of sizes 1 to
 * 256 and records the batch mean of one pre-normalisation feature and the accuracy of the network in training mode
 * (batch statistics) against evaluation mode (running statistics).
 */
import { generate, xy } from 'omai-engine/data'
import { spirals } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { BatchNorm1d, fit, Linear, ReLU, Sequential, type Params } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath, permutation } from 'omai-engine/random'
import { argmax, mean, take, tensor, toFlat, type Value } from 'omai-engine/tensor'

export interface BatchNormInput {
  /** Training minibatch size. */
  readonly batchSize: number
  readonly steps: number
  readonly learningRate: number
  /** Weight of each new batch in the running statistics. */
  readonly momentum: number
  readonly seed: number
}

export interface BatchNormStudy {
  /** The evaluation batch sizes. */
  readonly sizes: number[]
  /** Per size, the batch means of the feature over up to MAX_BATCHES test batches. */
  readonly batchMeans: number[][]
  /** The running mean of the feature after training, and its mean and standard deviation over the whole test set. */
  readonly runningMean: number
  readonly testMean: number
  readonly testStd: number
  /** Test accuracy in training mode (batch statistics) per evaluation batch size. */
  readonly trainModeAccuracy: number[]
  /** Test accuracy in evaluation mode (running statistics). */
  readonly evalAccuracy: number
  readonly losses: number[]
}

export const N_TRAIN = 256
export const N_TEST = 1024
export const WIDTH = 32
export const EVAL_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
const MAX_BATCHES = 48
/** The feature whose statistics are shown: unit 0 of the first layer, before its normalisation. */
const FEATURE = 0

export function batchNormStudy(input: BatchNormInput, progress: (f: number) => void = () => {}): BatchNormStudy {
  const root = keyFromPath(0, 5200, input.seed)
  const knobs = { arms: 2, noise: 0.05 }
  const train = generate(spirals, { knobs: { ...knobs, n: N_TRAIN }, key: foldIn(root, 0) }).data
  const test = generate(spirals, { knobs: { ...knobs, n: N_TEST }, key: foldIn(root, 1) }).data
  const norm = { momentum: input.momentum }
  const model = new Sequential(
    new Linear(2, WIDTH, { key: foldIn(root, 10) }),
    new BatchNorm1d(WIDTH, norm),
    new ReLU(),
    new Linear(WIDTH, WIDTH, { key: foldIn(root, 11) }),
    new BatchNorm1d(WIDTH, norm),
    new ReLU(),
    new Linear(WIDTH, 2, { key: foldIn(root, 12) }),
  )
  const result = fit(model, xy(train.x, train.y), {
    loss: crossEntropy,
    optimizer: adam({ learningRate: input.learningRate }),
    epochs: Math.max(1, Math.ceil((input.steps * input.batchSize) / N_TRAIN)),
    batchSize: input.batchSize,
    key: foldIn(root, 3),
  })
  progress(0.7)

  const labels = Array.from(toFlat(test.y), Number)
  const accuracyOf = (predicted: number[]) => {
    let hits = 0
    for (let i = 0; i < labels.length; i++) if (predicted[i] === labels[i]) hits++
    return hits / labels.length
  }
  const order = Array.from(toFlat(permutation(foldIn(root, 4), N_TEST)), Number)
  const first = model.layers[0] as Linear
  const firstParams = (model.params as Record<string, Params>)['0'] as Params
  const feature = (x: Value) => Array.from(toFlat(first.apply(firstParams, x)), Number)
  const all = feature(test.x).filter((_, i) => i % WIDTH === FEATURE)
  const testMean = all.reduce((s, v) => s + v, 0) / all.length
  const testStd = Math.sqrt(all.reduce((s, v) => s + (v - testMean) ** 2, 0) / all.length)

  const batchMeans: number[][] = []
  const trainModeAccuracy: number[] = []
  for (const size of EVAL_SIZES) {
    const predicted = new Array<number>(N_TEST).fill(-1)
    const means: number[] = []
    for (let start = 0; start < N_TEST; start += size) {
      const rows = order.slice(start, start + size)
      const x = take(test.x, tensor(rows), 0)
      // Training mode reads the batch statistics; the buffers are passed in so the module's own stay as trained.
      const out = toFlat(argmax(model.apply(model.params, x, { train: true, buffers: model.buffers }), -1))
      rows.forEach((row, k) => (predicted[row] = Number(out[k])))
      if (means.length < MAX_BATCHES) means.push(Number(toFlat(mean(first.apply(firstParams, x), 0))[FEATURE]))
    }
    batchMeans.push(means)
    trainModeAccuracy.push(accuracyOf(predicted))
  }
  model.eval()
  const evalAccuracy = accuracyOf(Array.from(toFlat(argmax(model.forward(test.x) as Value, -1)), Number))
  const running = (model.buffers as Record<string, Record<string, Value>>)['1']?.['running_mean']
  progress(1)
  return {
    sizes: EVAL_SIZES,
    batchMeans,
    runningMean: running ? Number(toFlat(running)[FEATURE]) : NaN,
    testMean,
    testStd,
    trainModeAccuracy,
    evalAccuracy,
    losses: [...result.losses],
  }
}
