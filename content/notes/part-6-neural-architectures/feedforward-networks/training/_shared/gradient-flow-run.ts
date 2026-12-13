/**
 * Training studies of a deep fully connected network, for the vanishing-gradient and initialisation notes, composed
 * from engine calls: two moons or two spirals (`generate`), a multilayer perceptron (`mlp`) whose weights are drawn
 * by the engine initialisers (`normalInit` with standard deviation 0.01, `xavierNormal`, `kaimingNormal`) with zero
 * biases, full-batch training by `fit` with SGD and momentum 0.9 (`sgd`), and a readout of the gradient of the
 * full-batch cross-entropy (`crossEntropy`, `grad`) with respect to every weight matrix, as one Frobenius norm per
 * layer. Every configuration draws its weights from the same keys, so the initialisations differ only in scale.
 */
import { grad } from 'omai-engine/autodiff'
import { generate, xy } from 'omai-engine/data'
import { moons, spirals } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { accuracyScore } from 'omai-engine/metrics'
import {
  fit,
  kaimingNormal,
  mlp,
  normalInit,
  ReLU,
  Sigmoid,
  Tanh,
  xavierNormal,
  zerosInit,
  type Module,
  type Params,
} from 'omai-engine/nn'
import { sgd } from 'omai-engine/optim'
import { foldIn, keyFromPath, type Key } from 'omai-engine/random'
import { argmax, item, sqrt, square, sum, tensor, toFlat, type Tensor, type Value } from 'omai-engine/tensor'

export type FlowActivation = 'sigmoid' | 'tanh' | 'relu'
export type FlowInit = 'small' | 'xavier' | 'he'
export type FlowData = 'moons' | 'spirals'

export const FLOW_INITS: FlowInit[] = ['small', 'xavier', 'he']

export const FLOW_INIT_LABEL: Record<FlowInit, string> = {
  small: '$\\mathcal{N}(0, 0.01^2)$',
  xavier: 'Xavier',
  he: 'He',
}

export interface FlowConfig {
  readonly activation: FlowActivation
  readonly init: FlowInit
}

export interface FlowInput {
  readonly configs: readonly FlowConfig[]
  readonly data: FlowData
  /** Hidden layers. */
  readonly depth: number
  readonly width: number
  readonly steps: number
  readonly learningRate: number
  readonly seed: number
}

export interface FlowRun {
  readonly config: FlowConfig
  /** Full-batch training loss per step. */
  readonly losses: number[]
  /** The steps the gradient norms were read at, from 0 to the last step. */
  readonly readSteps: number[]
  /** Per readout, the Frobenius norm of ∂L/∂W_l for l = 1 (input side) to depth + 1 (the output layer). */
  readonly gradNorms: number[][]
  readonly trainAccuracy: number
  readonly testAccuracy: number
  readonly status: string
}

export interface FlowStudy {
  readonly runs: FlowRun[]
}

export const N_TRAIN = 200
const N_TEST = 1000
/** Gradient readouts per run, besides step 0. */
const READOUTS = 10

const ACTIVATION: Record<FlowActivation, () => Module> = {
  sigmoid: () => new Sigmoid(),
  tanh: () => new Tanh(),
  relu: () => new ReLU(),
}

function initialWeight(init: FlowInit, key: Key, shape: readonly number[]): Tensor {
  switch (init) {
    case 'small':
      return normalInit(key, shape, 0, 0.01)
    case 'xavier':
      return xavierNormal(key, shape)
    case 'he':
      return kaimingNormal(key, shape, { nonlinearity: 'relu' })
  }
}

/** The engine's accuracy of the network's arg-max class against integer labels. */
function accuracy(model: Module, x: Value, y: Value): number {
  const predicted = Array.from(toFlat(argmax(model.forward(x) as Value, -1)), Number)
  return accuracyScore(Array.from(toFlat(y), Number), predicted).estimate.value
}

export function flowStudy(input: FlowInput, progress: (f: number) => void = () => {}): FlowStudy {
  const root = keyFromPath(0, 5100, input.seed)
  const generator = input.data === 'spirals' ? spirals : moons
  const knobs: Record<string, number> = input.data === 'spirals' ? { arms: 2, noise: 0.05 } : { noise: 0.15 }
  const train = generate(generator, { knobs: { ...knobs, n: N_TRAIN }, key: foldIn(root, 0) }).data
  const test = generate(generator, { knobs: { ...knobs, n: N_TEST }, key: foldIn(root, 1) }).data
  const widths = [2, ...Array.from({ length: input.depth }, () => input.width), 2]
  const every = Math.max(1, Math.round(input.steps / READOUTS))

  const runs = input.configs.map((config, r): FlowRun => {
    const model = mlp(widths, { activation: ACTIVATION[config.activation], key: foldIn(root, 2) })
    const named = model.namedParameters()
    // Linear layers sit at even indices of the Sequential: 0, 2, 4, …
    const layers = Object.keys(named)
      .filter((path) => path.endsWith('.weight'))
      .map((path) => path.split('.')[0] ?? '0')
      .sort((a, b) => Number(a) - Number(b))
    const state: Record<string, Tensor> = {}
    layers.forEach((layer, l) => {
      const shape = named[`${layer}.weight`]?.shape ?? [1, 1]
      state[`${layer}.weight`] = initialWeight(config.init, foldIn(root, 100 + l), shape)
      state[`${layer}.bias`] = zerosInit([shape[0] ?? 1])
    })
    model.loadStateDict(state)
    const gradient = grad((params: Params) => crossEntropy(model.apply(params, train.x), train.y))
    const result = fit(model, xy(train.x, train.y), {
      loss: crossEntropy,
      optimizer: sgd({ learningRate: input.learningRate, momentum: 0.9 }),
      epochs: input.steps,
      key: foldIn(root, 3),
      readouts: {
        norms: {
          every,
          read: (params) => {
            const g = gradient(params) as unknown as Record<string, Record<string, Value>>
            return tensor(
              layers.map((layer) => {
                const w = g[layer]?.['weight']
                return w ? item(sqrt(sum(square(w)))) : 0
              }),
            )
          },
        },
      },
    })
    const records = result.readouts['norms'] ?? []
    progress((r + 1) / input.configs.length)
    return {
      config,
      losses: [...result.losses],
      readSteps: records.map((record) => record.step),
      gradNorms: records.map((record) => Array.from(toFlat(record.value as Value), Number)),
      trainAccuracy: accuracy(model, train.x, train.y),
      testAccuracy: accuracy(model, test.x, test.y),
      status: result.status,
    }
  })
  return { runs }
}
