/**
 * The grokking showcase's training run (Power et al., 2022), composed from omai-engine calls (a lab copy of the site's
 * chapter run with L-BFGS added): the whole table of `a op b mod p` from `modularArithmetic`, split at random into
 * training and test equations; a network that embeds a and b (`Embedding`, one table shared by both operands),
 * concatenates the two embeddings and maps them through one hidden ReLU layer to p logits; full-batch AdamW
 * (`adamw`, β₂ = 0.98, decoupled decay λ, stepped by `minimizer`) on the cross-entropy of the training equations, or
 * full-batch L-BFGS (`lbfgsAlgorithm`) on the cross-entropy plus (λ/2)‖θ‖². The curves are kept every 10 steps and the
 * flat parameters at about 30 checkpoints; the page rebuilds the network with {@link grokkingModel}. Plain arrays only,
 * so the run crosses from the worker as it is.
 */
import { generate } from 'omai-engine/data'
import { modularArithmetic, type ModularOperation } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { Embedding, Flatten, Linear, ReLU, Sequential, type Params } from 'omai-engine/nn'
import { adamw, globalNorm, lbfgsAlgorithm, minimizer } from 'omai-engine/optim'
import { foldIn, keyFromPath } from 'omai-engine/random'
import { add, argmax, equal, item, mean, mul, ravel, square, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export type GrokkingMethod = 'adamw' | 'lbfgs'

/** What one run needs (plain data, so it crosses to the worker). */
export interface GrokkingInput {
  readonly p: number
  readonly op: ModularOperation
  /** The share of the table used for training. */
  readonly fraction: number
  readonly weightDecay: number
  readonly width: number
  readonly steps: number
  readonly stepSize: number
  readonly method: GrokkingMethod
  readonly memory: number
  readonly seed: number
}

/** The embedding dimension and the record interval of the curves. */
export const EMBED = 32
const RECORD_EVERY = 10

export interface GrokkingCheckpoint {
  readonly step: number
  /** All parameters of the network, flattened by `ravel`. */
  readonly params: number[]
}

export interface GrokkingRun {
  readonly input: GrokkingInput
  /** Steps taken (L-BFGS can stop early). */
  readonly steps: number
  readonly train: number
  readonly test: number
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
 * The network: a shared embedding of the residues, [E_a, E_b] → `width` ReLU units → p logits. Layer 0 is the
 * embedding, layer 2 the hidden layer and layer 4 the output layer; the first four layers give the hidden activations.
 */
export function grokkingModel(p: number, width: number, seed = 0) {
  const root = keyFromPath(seed, 'lab-grokking-model')
  const layers = [
    new Embedding(p, EMBED, { key: foldIn(root, 1) }),
    new Flatten(1),
    new Linear(2 * EMBED, width, { key: foldIn(root, 2) }),
    new ReLU(),
    new Linear(width, p, { key: foldIn(root, 3) }),
  ] as const
  return { model: new Sequential(...layers), hidden: new Sequential(...layers.slice(0, 4)) }
}

/** The table of a op b mod p, shuffled by the generator: operand pairs and answers. */
export function modularTable(p: number, op: ModularOperation, seed: number) {
  const made = generate(modularArithmetic, {
    knobs: { modulus: p, operation: op, all: true },
    key: keyFromPath(seed, 'lab-grokking-data', p, op),
  })
  const offset = made.data.vocabulary.indexOf('0')
  const inputs = toFlat(made.data.inputs)
  const targets = toFlat(made.data.targets)
  const rows = targets.length
  const w = inputs.length / rows
  const pairs = Array.from({ length: rows }, (_, i) => [
    (inputs[i * w] ?? 0) - offset,
    (inputs[i * w + 2] ?? 0) - offset,
  ])
  return { pairs, answers: targets.map((t) => t - offset) }
}

/** Train the modular-arithmetic network; yields the share done and returns the curves and checkpoints. */
export function* grokkingRun(input: GrokkingInput): Generator<number, GrokkingRun> {
  const { p, op, fraction, weightDecay, steps } = input
  const table = modularTable(p, op, input.seed)
  const rows = table.answers.length
  const nTrain = Math.max(1, Math.min(rows - 1, Math.round(fraction * rows)))
  const trainX = tensor(table.pairs.slice(0, nTrain))
  const trainY = tensor(table.answers.slice(0, nTrain))
  const testX = tensor(table.pairs.slice(nTrain))
  const testY = tensor(table.answers.slice(nTrain))
  const { model } = grokkingModel(p, input.width, input.seed)
  const params0 = model.params
  const unravel = ravel(params0).unravel
  const apply = (q: Params, x: Value) => model.apply(q, x)
  const accuracy = (logits: Value, y: Value) => item(mean(equal(argmax(logits, 1), y)))

  // AdamW decays the weights itself; L-BFGS minimises the penalised objective.
  const lossOf = (q: Params) => crossEntropy(apply(q, trainX), trainY)
  const penalised = (q: Params) => add(lossOf(q), mul(square(globalNorm(q)), weightDecay / 2))
  const next: () => { params: Params; done: boolean } | null = (() => {
    if (input.method === 'lbfgs') {
      const it = iterate(
        lbfgsAlgorithm((q) => penalised(q as Params), params0, { memory: input.memory }),
        {
          seed: 0,
          maxSteps: steps + 1,
        },
      )
      return () => {
        const r = it.next()
        return r.done ? null : { params: unravel(Array.from(r.value.state.x)), done: r.value.status !== undefined }
      }
    }
    const optimiser = adamw({ learningRate: input.stepSize, b2: 0.98, weightDecay })
    const it = iterate(
      minimizer((q) => lossOf(q as Params), params0, optimiser),
      { seed: 0, maxSteps: steps + 1 },
    )
    return () => {
      const r = it.next()
      return r.done ? null : { params: r.value.state.params as Params, done: false }
    }
  })()

  const curves: GrokkingRun['curves'] = {
    steps: [],
    trainAccuracy: [],
    testAccuracy: [],
    trainLoss: [],
    testLoss: [],
    weightNorm: [],
  }
  const record = (t: number, q: Params) => {
    const train = apply(q, trainX)
    const test = apply(q, testX)
    curves.steps.push(t)
    curves.trainAccuracy.push(accuracy(train, trainY))
    curves.testAccuracy.push(accuracy(test, testY))
    curves.trainLoss.push(item(crossEntropy(train, trainY)))
    curves.testLoss.push(item(crossEntropy(test, testY)))
    curves.weightNorm.push(item(globalNorm(q)))
  }
  const checkpointEvery = Math.max(RECORD_EVERY, Math.round(steps / 30 / RECORD_EVERY) * RECORD_EVERY)
  const checkpoints: GrokkingCheckpoint[] = []
  const first = next()
  if (!first) throw new Error('grokkingRun: no start')
  let state = first
  record(0, state.params)
  checkpoints.push({ step: 0, params: Array.from(ravel(state.params).flat) })
  yield 0
  let taken = 0
  for (let t = 1; t <= steps; t++) {
    const s = next()
    if (s) state = s
    taken = t
    const last = t === steps || !s || s.done || !Number.isFinite(curves.trainLoss.at(-1) ?? 0)
    if (t % RECORD_EVERY === 0 || last) record(t, state.params)
    if (t % checkpointEvery === 0 || last) {
      checkpoints.push({ step: t, params: Array.from(ravel(state.params).flat) })
      yield t / steps
    }
    if (last) break
  }
  return { input, steps: taken, train: nTrain, test: rows - nTrain, curves, checkpoints }
}
