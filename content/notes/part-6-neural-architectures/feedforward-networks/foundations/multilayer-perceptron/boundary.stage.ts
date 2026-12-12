/**
 * The training run of the decision-boundary figure, in the stage worker: a multilayer perceptron from omai-engine's
 * `mlp` (`depth` hidden layers of `width` units, ReLU or tanh, one logit out) fitted with `fit` by full-batch Adam on
 * the binary cross-entropy of its logit, on one of the engine's two-dimensional classification sets. The predicted
 * probability of class 1 on a grid, the training loss and the training accuracy are read at about 40 steps.
 */

import { generate, xy } from 'omai-engine/data'
import { circles, moons, spirals, xor } from 'omai-engine/datasets'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { fit, mlp, Tanh } from 'omai-engine/nn'
import { expit } from 'omai-engine/numerics/special'
import { adam } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { item, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

export type BoundaryDataset = 'moons' | 'circles' | 'xor' | 'spirals'
export type BoundaryActivation = 'relu' | 'tanh'

/** The run's input. */
export type BoundaryInput = {
  dataset: BoundaryDataset
  width: number
  depth: number
  activation: BoundaryActivation
  steps: number
  rate: number
  seed: number
}

/** One checkpoint: the step, the training loss and accuracy, and P(class 1) on the grid, row by row from the bottom. */
export type BoundaryCheckpoint = { step: number; loss: number; accuracy: number; field: number[] }

/** The run: its input, the data, the grid's axes, the parameter count and the checkpoints from step 0. */
export type BoundaryRun = {
  input: BoundaryInput
  data: { x: number[]; y: number[]; label: number[] }
  gx: number[]
  gy: number[]
  parameters: number
  checkpoints: BoundaryCheckpoint[]
}

/** Grid points per axis. */
export const GRID = 49
const POINTS = 200

/** The training set: 200 points of an engine generator, seeded. */
function dataset(name: BoundaryDataset, seed: number): { x: number[][]; y: number[] } {
  const key = keyFromPath(seed, 31, ['moons', 'circles', 'xor', 'spirals'].indexOf(name))
  const g =
    name === 'moons'
      ? generate(moons, { knobs: { n: POINTS, noise: 0.15, spacing: 'random' }, key })
      : name === 'circles'
        ? generate(circles, { knobs: { n: POINTS, noise: 0.08, factor: 0.5 }, key })
        : name === 'xor'
          ? generate(xor, { knobs: { n: POINTS }, key })
          : generate(spirals, { knobs: { n: POINTS, arms: 2, turns: 1, noise: 0.05 }, key })
  return { x: toArray(g.data.x) as number[][], y: toFlat(g.data.y) }
}

/** Evenly spaced points covering the data with a margin of a tenth of the range. */
function axis(values: readonly number[]): number[] {
  const lo = Math.min(...values)
  const hi = Math.max(...values)
  const pad = 0.1 * (hi - lo || 1)
  return Array.from({ length: GRID }, (_, i) => lo - pad + ((hi - lo + 2 * pad) * i) / (GRID - 1))
}

export function boundaryRun(input: BoundaryInput, progress: (fraction: number) => void): BoundaryRun {
  const { dataset: name, width, depth, activation, steps, rate, seed } = input
  const { x, y } = dataset(name, seed)
  const gx = axis(x.map((p) => p[0]))
  const gy = axis(x.map((p) => p[1]))
  const grid = tensor(gy.flatMap((v) => gx.map((u) => [u, v])))
  const inputs = tensor(x)
  const widths = [2, ...Array.from({ length: depth }, () => width), 1]
  const net = mlp(widths, {
    key: keyFromPath(seed, 32),
    ...(activation === 'tanh' ? { activation: () => new Tanh() } : {}),
  })
  const every = Math.max(1, Math.round(steps / 40))
  const accuracy = (logits: Value): number => {
    const z = toFlat(logits)
    return z.reduce((a, v, i) => a + ((v > 0 ? 1 : 0) === y[i] ? 1 : 0), 0) / z.length
  }
  const result = fit(
    net,
    xy(
      x,
      y.map((v) => [v]),
    ),
    {
      loss: (prediction, target) => binaryCrossEntropyWithLogits(prediction, target),
      optimizer: adam({ learningRate: rate }),
      epochs: steps,
      key: keyFromPath(seed, 33),
      readouts: {
        field: { every, read: (_p, scope) => expit(scope.apply(grid)) },
        accuracy: { every, read: (_p, scope) => accuracy(scope.apply(inputs)) },
        loss: {
          every,
          read: (_p, scope) => item(binaryCrossEntropyWithLogits(scope.apply(inputs), tensor(y.map((v) => [v])))),
        },
      },
    },
  )
  progress(1)
  const fields = result.readouts['field'] ?? []
  const accuracies = result.readouts['accuracy'] ?? []
  const losses = result.readouts['loss'] ?? []
  return {
    input,
    data: { x: x.map((p) => p[0]), y: x.map((p) => p[1]), label: y },
    gx,
    gy,
    parameters: net.parameterCount(),
    checkpoints: fields.map((r, i) => ({
      step: r.step,
      loss: Number(losses[i]?.value ?? NaN),
      accuracy: Number(accuracies[i]?.value ?? NaN),
      field: toFlat(r.value as Value),
    })),
  }
}
