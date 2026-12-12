/**
 * A causal convolutional autoregressive model (the engine's CausalConv1d layers with a 1 x 1 head) trained by maximum
 * likelihood on lag-copy binary sequences, run in the site's stage worker. The input is the sequence shifted right by
 * one, so the logit at position i reads elements before i only, and one pass gives every conditional p(x_i | x_<i).
 * Returns the held-out bits of each conditional, the true ones, and statistics of sequences sampled one element at a
 * time from the trained model.
 */
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { blocks, Conv1d, fit, receptiveFieldSize, Sequential, Tanh, type Module } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath, uniform } from 'omai-engine/random'
import { fromStorage, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { xy } from 'omai-engine/data'
import { lagCopySequences, SEQUENCE_LENGTH, trueConditionalBits } from '../_shared/lag-copy'

/** The data, the network and its training run. */
export interface CausalFitInput {
  /** The lag g: element i copies element i - g. */
  readonly lag: number
  /** Probability epsilon that a copy is flipped. */
  readonly flip: number
  /** Causal convolution layers L, kernel 2. */
  readonly layers: number
  /** Dilations 1, 2, 4, ... (WaveNet's ladder) instead of 1 in every layer. */
  readonly doubling: boolean
  readonly channels: number
  readonly steps: number
  readonly learningRate: number
  readonly seed: number
}

/** The trained model's conditionals on held-out data and its samples. */
export interface CausalFitResult {
  readonly input: CausalFitInput
  /** Past elements each conditional can read: the receptive field over the shifted input. */
  readonly reach: number
  /** Mean -log2 p(x_i | x_<i) over the held-out sequences, per position. */
  readonly modelBits: number[]
  /** The exact conditional entropies, per position. */
  readonly trueBits: number[]
  /** Training loss (mean cross-entropy per element, nats) per step. */
  readonly losses: number[]
  /** Share of copied positions (i >= g) whose sampled value equals the sampled value g places back. */
  readonly sampleAgreement: number
  /** A few sampled sequences, rows of 0/1. */
  readonly samples: number[][]
}

const TRAIN = 512
const HELD_OUT = 1024
const SAMPLES = 512
const SHOWN = 8

/** The input of the network: [n, 1, d] with x_{i-1} mapped to +-1 at position i and 0 (unknown) at position 0. */
function shifted(rows: readonly (readonly number[])[], d: number): Value {
  const data = new Float64Array(rows.length * d)
  rows.forEach((x, r) => {
    for (let i = 1; i < d; i++) data[r * d + i] = 2 * (x[i - 1] ?? 0) - 1
  })
  return fromStorage(data, [rows.length, 1, d], 'float64')
}

const targets = (rows: readonly (readonly number[])[], d: number): Value =>
  fromStorage(Float64Array.from(rows.flat()), [rows.length, 1, d], 'float64')

const log2Sigmoid = (z: number): number => -Math.log2(1 + Math.exp(-z))

/**
 * Train the causal model and evaluate it.
 *
 * @param input - Data, network and training options.
 * @param progress - Called with the fraction of training done.
 * @returns Held-out bits per position, the truth and sample statistics.
 */
export function trainCausalModel(input: CausalFitInput, progress: (fraction: number) => void): CausalFitResult {
  const d = SEQUENCE_LENGTH
  const { lag, flip, layers, doubling, channels, steps, learningRate, seed } = input
  const data = { d, lag, flip, seed }
  const train = lagCopySequences(TRAIN, { ...data, stream: 1 })
  const test = lagCopySequences(HELD_OUT, { ...data, stream: 2 })
  const dilations = Array.from({ length: layers }, (_, l) => (doubling ? 2 ** l : 1))
  const parts: Module[] = []
  dilations.forEach((dilation, l) => {
    parts.push(new blocks.CausalConv1d(l === 0 ? 1 : channels, channels, 2, { dilation, key: keyFromPath(seed, 3, l) }))
    parts.push(new Tanh())
  })
  parts.push(new Conv1d(channels, 1, 1, { key: keyFromPath(seed, 4) }))
  const net = new Sequential(...parts)
  const reach = receptiveFieldSize(dilations.map((dilation) => ({ kernel: 2, dilation })))

  const xTrain = shifted(train, d)
  const yTrain = targets(train, d)
  let done = 0
  const run = fit(net, xy([[0]], [[0]]), {
    objective: (params, _batch, scope) => {
      done++
      if (done % 20 === 0) progress(Math.min(1, done / steps))
      return binaryCrossEntropyWithLogits(scope.apply(params, xTrain), yTrain)
    },
    optimizer: adam({ learningRate }),
    epochs: steps,
    key: keyFromPath(seed, 5),
  })

  // Held-out bits of each conditional, all positions from one parallel pass.
  const logits = toFlat(net.forward(shifted(test, d)))
  const modelBits = Array.from({ length: d }, () => 0)
  test.forEach((x, r) => {
    for (let i = 0; i < d; i++) {
      const z = logits[r * d + i] ?? 0
      modelBits[i] = (modelBits[i] ?? 0) - log2Sigmoid(x[i] === 1 ? z : -z) / HELD_OUT
    }
  })

  // Ancestral sampling: d sequential passes, each fixing one more element of every sequence.
  const u = toArray(uniform(keyFromPath(seed, 6), [SAMPLES, d])) as number[][]
  const samples = Array.from({ length: SAMPLES }, () => Array.from({ length: d }, () => 0))
  for (let i = 0; i < d; i++) {
    const z = toFlat(net.forward(shifted(samples, d)))
    samples.forEach((x, r) => {
      x[i] = (u[r]?.[i] ?? 1) < 1 / (1 + Math.exp(-(z[r * d + i] ?? 0))) ? 1 : 0
    })
  }
  let agree = 0
  let copies = 0
  for (const x of samples)
    for (let i = lag; i < d; i++) {
      copies++
      if (x[i] === x[i - lag]) agree++
    }

  return {
    input,
    reach,
    modelBits,
    trueBits: trueConditionalBits(d, lag, flip),
    losses: [...run.losses],
    sampleAgreement: copies > 0 ? agree / copies : Number.NaN,
    samples: samples.slice(0, SHOWN),
  }
}
