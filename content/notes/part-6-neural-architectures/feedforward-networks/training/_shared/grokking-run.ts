/**
 * The grokking run of the grokking note (Power et al., 2022), composed from engine calls: the whole table of
 * `a op b mod p` from `modularArithmetic`, split at random into training and test equations; a network that embeds
 * a and b (`Embedding`, one table shared by both operands), concatenates the two embeddings and maps them through one
 * hidden ReLU layer to p logits; full-batch AdamW (`adamw`) on the cross-entropy of the training equations by `fit`.
 * Readouts keep the accuracies, losses and parameter norm every `recordEvery` steps, and the embedding table and the
 * network's answer to every equation every `checkpointEvery` steps.
 */
import { generate, xy } from 'omai-engine/data'
import { modularArithmetic, type ModularOperation } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { Embedding, fit, Flatten, Linear, ReLU, Sequential, type Params } from 'omai-engine/nn'
import { adamw, globalNorm } from 'omai-engine/optim'
import { foldIn, keyFromPath } from 'omai-engine/random'
import { argmax, item, mean, equal, tensor, toFlat, type Value } from 'omai-engine/tensor'

export interface GrokkingInput {
  readonly p: number
  readonly op: ModularOperation
  /** The share of the table used for training. */
  readonly fraction: number
  readonly weightDecay: number
  readonly width?: number
  readonly embed?: number
  readonly steps?: number
  readonly stepSize?: number
  readonly recordEvery?: number
  readonly checkpointEvery?: number
  readonly seed?: number
}

export interface GrokkingCheckpoint {
  readonly step: number
  /** The embedding table, p × embed row-major. */
  readonly embedding: number[]
  /** The network's answer to a op b for every a (rows) and b (columns), p × p row-major. */
  readonly table: number[]
}

export interface GrokkingRun {
  readonly p: number
  readonly steps: number
  readonly embed: number
  readonly curves: {
    readonly steps: number[]
    readonly trainAccuracy: number[]
    readonly testAccuracy: number[]
    readonly trainLoss: number[]
    readonly testLoss: number[]
    readonly weightNorm: number[]
  }
  readonly checkpoints: GrokkingCheckpoint[]
}

/**
 * Train the modular-arithmetic network and record its curves and checkpoints.
 *
 * @param input - The task, the split and the optimiser's settings.
 * @param progress - Called with the fraction of steps done.
 * @returns The run, as plain arrays.
 */
export function grokkingRun(input: GrokkingInput, progress: (fraction: number) => void = () => {}): GrokkingRun {
  const { p, op, fraction, weightDecay } = input
  const width = input.width ?? 128
  const embed = input.embed ?? 32
  const steps = input.steps ?? 1200
  const recordEvery = input.recordEvery ?? 10
  const checkpointEvery = input.checkpointEvery ?? 40
  const root = keyFromPath(0, 'grokking', p, op, input.seed ?? 42)

  // The whole table, shuffled by the generator; tokens are numbers offset by the special tokens.
  const made = generate(modularArithmetic, { knobs: { modulus: p, operation: op, all: true }, key: foldIn(root, 0) })
  const offset = made.data.vocabulary.indexOf('0')
  const inputs = toFlat(made.data.inputs)
  const targets = toFlat(made.data.targets)
  const rows = targets.length
  const width0 = inputs.length / rows
  const pairs = Array.from({ length: rows }, (_, i) => [
    Number(inputs[i * width0]) - offset,
    Number(inputs[i * width0 + 2]) - offset,
  ])
  const answers = Array.from(targets, (t) => Number(t) - offset)
  const nTrain = Math.max(1, Math.min(rows - 1, Math.round(fraction * rows)))
  const trainX = tensor(pairs.slice(0, nTrain))
  const trainY = tensor(answers.slice(0, nTrain))
  const testX = tensor(pairs.slice(nTrain))
  const testY = tensor(answers.slice(nTrain))
  const everyPair = tensor(Array.from({ length: p * p }, (_, i) => [Math.floor(i / p), i % p]))

  const model = new Sequential(
    new Embedding(p, embed, { key: foldIn(root, 1) }),
    new Flatten(1),
    new Linear(2 * embed, width, { key: foldIn(root, 2) }),
    new ReLU(),
    new Linear(width, p, { key: foldIn(root, 3) }),
  )
  const accuracy = (logits: Value, y: Value) => item(mean(equal(argmax(logits, 1), y)))
  const metric = (read: (apply: (x: Value) => Value) => number) => ({
    every: recordEvery,
    read: (_p: Params, scope: { apply: (x: Value) => Value }) => read(scope.apply),
  })
  const result = fit(model, xy(trainX, trainY), {
    loss: (logits, y) => crossEntropy(logits, y),
    optimizer: adamw({ learningRate: input.stepSize ?? 0.01, weightDecay }),
    epochs: steps,
    key: foldIn(root, 4),
    readouts: {
      trainAccuracy: metric((apply) => accuracy(apply(trainX), trainY)),
      testAccuracy: metric((apply) => accuracy(apply(testX), testY)),
      trainLoss: metric((apply) => item(crossEntropy(apply(trainX), trainY))),
      testLoss: metric((apply) => item(crossEntropy(apply(testX), testY))),
      weightNorm: { every: recordEvery, read: (params) => item(globalNorm(params)) },
      embedding: { every: checkpointEvery, read: (params) => (params['0'] as Params)['weight'] as Value },
      table: { every: checkpointEvery, read: (_params, scope) => argmax(scope.apply(everyPair), 1) },
    },
    callbacks: [
      {
        name: 'progress',
        onBatchEnd: (ctx) => {
          if (ctx.step % 20 === 0) progress(ctx.step / steps)
        },
      },
    ],
  })
  const series = (name: string) => (result.readouts[name] ?? []).map((r) => Number(r.value))
  const flat = (name: string) =>
    (result.readouts[name] ?? []).map((r) => ({ step: r.step, values: Array.from(toFlat(r.value as Value), Number) }))
  const tables = flat('table')
  const embeddings = flat('embedding')
  progress(1)
  return {
    p,
    steps,
    embed,
    curves: {
      steps: (result.readouts['trainAccuracy'] ?? []).map((r) => r.step),
      trainAccuracy: series('trainAccuracy'),
      testAccuracy: series('testAccuracy'),
      trainLoss: series('trainLoss'),
      testLoss: series('testLoss'),
      weightNorm: series('weightNorm'),
    },
    checkpoints: tables.map((t, i) => ({ step: t.step, table: t.values, embedding: embeddings[i]?.values ?? [] })),
  }
}
