/**
 * Dropout on a small regression problem, for the dropout note, composed from engine calls: twelve noisy points of one
 * period of a sine (`sineCurve`), a network with two hidden ReLU layers (`Linear`, `ReLU`, `Dropout` in a
 * `Sequential`), full-batch Adam with a cosine decay of the step size (`adam`, `cosineDecay`) run by `fit`. The same
 * network is trained twice from the same initial weights, without dropout and with drop probability p. The dropout
 * network is read in evaluation mode (the test network) and in training mode under several keys (thinned subnetworks,
 * each with its own mask), the passes of the engine's Monte Carlo dropout predictive (`mcDropoutPredict`), whose mean is
 * compared with the test network.
 */
import { generate, xy } from 'omai-engine/data'
import { mcDropoutPredict } from 'omai-engine/learn'
import { sineCurve } from 'omai-engine/datasets'
import { mse } from 'omai-engine/losses'
import { Dropout, fit, Linear, ReLU, Sequential, type Module } from 'omai-engine/nn'
import { adam, cosineDecay } from 'omai-engine/optim'
import { foldIn, keyFromPath, type Key } from 'omai-engine/random'
import { item, linspace, reshape, toFlat, type Value } from 'omai-engine/tensor'

export const N_TRAIN = 12
export const NOISE = 0.25
const GRID = 121
const LEARNING_RATE = 0.01

export interface DropoutInput {
  /** Drop probability of the hidden units. */
  readonly p: number
  readonly width: number
  readonly epochs: number
  /** Thinned subnetworks to draw. */
  readonly draws: number
  readonly seed: number
}

export interface DropoutStudy {
  readonly grid: number[]
  readonly truth: number[]
  readonly x: number[]
  readonly y: number[]
  /** The network trained without dropout. */
  readonly plain: number[]
  /** The dropout network in evaluation mode: every unit kept, no rescaling. */
  readonly test: number[]
  /** The dropout network in training mode, one mask per draw. */
  readonly draws: number[][]
  /** Mean squared distance from the true function on the grid. */
  readonly plainError: number
  readonly testError: number
  /** Training mean squared error, in evaluation mode. */
  readonly plainTrain: number
  readonly testTrain: number
  /** Root mean square gap between the test network and the average of the drawn subnetworks. */
  readonly averageGap: number
}

function network(p: number, width: number, key: Key): Module {
  const layers: Module[] = [new Linear(1, width, { key: foldIn(key, 0) }), new ReLU()]
  if (p > 0) layers.push(new Dropout(p))
  layers.push(new Linear(width, width, { key: foldIn(key, 1) }), new ReLU())
  if (p > 0) layers.push(new Dropout(p))
  layers.push(new Linear(width, 1, { key: foldIn(key, 2) }))
  return new Sequential(...layers)
}

const flat = (v: Value): number[] => Array.from(toFlat(v), Number)

export function dropoutStudy(input: DropoutInput, progress: (f: number) => void = () => {}): DropoutStudy {
  const root = keyFromPath(0, 7300, input.seed)
  const generated = generate(sineCurve, { knobs: { n: N_TRAIN, noise: NOISE }, key: foldIn(root, 0) })
  const x = reshape(generated.data.x, [-1, 1])
  const y = reshape(generated.data.y, [-1, 1])
  const gx = reshape(linspace(0, 1, GRID), [-1, 1])
  const truthFn = generated.truth.regressionFunction
  const gy = truthFn ? reshape(truthFn(gx), [-1, 1]) : reshape(linspace(0, 0, GRID), [-1, 1])

  const train = (p: number): Module => {
    const model = network(p, input.width, foldIn(root, 10))
    fit(model, xy(x, y), {
      loss: mse,
      optimizer: adam({ learningRate: cosineDecay(LEARNING_RATE, input.epochs) }),
      epochs: input.epochs,
      key: foldIn(root, 3),
    })
    return model.eval()
  }
  const plain = train(0)
  progress(0.45)
  const dropped = train(input.p)
  progress(0.9)

  const test = flat(dropped.forward(gx) as Value)
  // Thinned subnetworks: one stochastic forward pass per key foldIn(key, t), t = 0, …, draws − 1.
  const thinned = (key: Key): Value => reshape(dropped.forward(gx, { train: true, key }) as Value, [-1])
  const mc =
    input.draws > 0
      ? mcDropoutPredict(thinned, { passes: input.draws, kind: 'regression', key: foldIn(root, 100) })
      : undefined
  const draws = mc ? mc.samples.map(flat) : []
  const average = mc ? flat(mc.mean) : test
  const averageGap = Math.sqrt(test.reduce((s, v, i) => s + (v - (average[i] ?? 0)) ** 2, 0) / test.length)
  progress(1)
  return {
    grid: flat(gx),
    truth: flat(gy),
    x: flat(x),
    y: flat(y),
    plain: flat(plain.forward(gx) as Value),
    test,
    draws,
    plainError: item(mse(plain.forward(gx) as Value, gy)),
    testError: item(mse(dropped.forward(gx) as Value, gy)),
    plainTrain: item(mse(plain.forward(x) as Value, y)),
    testTrain: item(mse(dropped.forward(x) as Value, y)),
    averageGap,
  }
}
