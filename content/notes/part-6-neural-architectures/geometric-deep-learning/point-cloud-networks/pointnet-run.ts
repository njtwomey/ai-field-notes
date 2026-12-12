/**
 * The training run behind the PointNet figure: a shared per-point MLP, a max pool and a classifier, trained to tell
 * noisy 2-D outlines of circles, squares and triangles apart. Layers, loss, optimiser, the pool and the critical set are
 * omai calls; the clouds are composed from omai's keyed uniform draws (_shared/synthetic.ts).
 */
import { crossEntropy } from 'omai-engine/losses'
import { functional, mlp, ReLU, Sequential, setPool, type Params as ModuleParams } from 'omai-engine/nn'
import { adam, minimizer } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import {
  argmax,
  fromStorage,
  reshape,
  softmax,
  tensor,
  toArray,
  toFlat,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { CLOUD_SHAPES, shapeClouds } from '../_shared/synthetic'

export { CLOUD_SHAPES }

/** Points per cloud, clouds for training and for testing, and the width of the pooled feature. */
export const POINTS = 32
export const TRAIN = 30
export const TEST = 30
export const WIDTH = 16
/** Optimiser steps between checkpoints. */
const EVERY = 10

/** φ: a point to WIDTH features through a hidden ReLU layer, with a ReLU on the output; ρ: WIDTH to 3 class logits. */
const PHI = functional(new Sequential(mlp([2, WIDTH, WIDTH]), new ReLU()))
const RHO = functional(mlp([WIDTH, WIDTH, 3]))
export type Params = { phi: ModuleParams; rho: ModuleParams }

export type Setup = { rotate: boolean; steps: number; rate: number; seed: number }
export type Checkpoint = { step: number; loss: number; train: number; test: number; params: Params }

/** Clouds packed into one batch: the points `[B, K, 2]` (zeros past a cloud's size) and the validity mask `[B, K]`. */
type PaddedSets = { x: Tensor; mask: Tensor }

/** Pack clouds into one padded batch (layout only: each point in its own row, padding masked out). */
function padSets(sets: readonly (readonly (readonly number[])[])[]): PaddedSets {
  const B = sets.length
  const K = Math.max(1, ...sets.map((s) => s.length))
  const x = new Float64Array(B * K * 2)
  const mask = new Uint8Array(B * K)
  sets.forEach((s, b) =>
    s.forEach((point, k) => {
      x[(b * K + k) * 2] = point[0]
      x[(b * K + k) * 2 + 1] = point[1]
      mask[b * K + k] = 1
    }),
  )
  return { x: fromStorage(x, [B, K, 2], 'float64'), mask: fromStorage(mask, [B, K], 'bool') }
}

const data = (rotate: boolean) => {
  const all = shapeClouds(keyFromPath(0, 'pointnet/data', rotate ? 'rotated' : 'upright'), {
    count: TRAIN + TEST,
    points: POINTS,
    noise: 0.06,
    rotate,
  })
  return {
    clouds: all.clouds,
    labels: all.labels,
    train: padSets(all.clouds.slice(0, TRAIN)),
    test: padSets(all.clouds.slice(TRAIN)),
  }
}
export const DATA = { upright: data(false), rotated: data(true) }

/** Per-point features φ(x_i) of a batch of clouds, `[B, K, WIDTH]`. */
function features(p: Params, x: Value): Value {
  const [B, K] = x.shape
  return reshape(PHI.apply(p.phi, reshape(x, [B * K, 2])), [B, K, WIDTH])
}

/** Class logits of a padded batch: ρ(max_i φ(x_i)). */
function logits(p: Params, b: PaddedSets): Value {
  return RHO.apply(p.rho, setPool(features(p, b.x), b.mask, 'max'))
}

const accuracy = (p: Params, b: PaddedSets, labels: readonly number[]) => {
  const predicted = toFlat(argmax(logits(p, b), 1))
  return labels.filter((l, i) => predicted[i] === l).length / labels.length
}

/** Full-batch Adam on the training clouds, with train and test accuracy every few steps. */
export function* pointNetRun(setup: Setup): Generator<Checkpoint> {
  const d = setup.rotate ? DATA.rotated : DATA.upright
  const yTrain = tensor(d.labels.slice(0, TRAIN))
  const start: Params = {
    phi: PHI.init(keyFromPath(0, 'pointnet/init', setup.seed, 'phi')),
    rho: RHO.init(keyFromPath(0, 'pointnet/init', setup.seed, 'rho')),
  }
  const it = iterate(
    minimizer((p) => crossEntropy(logits(p as Params, d.train), yTrain), start, adam({ learningRate: setup.rate })),
    { maxSteps: setup.steps },
  )
  let state: { params: Params; loss: number } | null = null
  for (let step = 0; step <= setup.steps; step++) {
    const next = it.next()
    if (!next.done && Number.isFinite(next.value.state.value))
      state = { params: next.value.state.params as Params, loss: next.value.state.value }
    if (state && (step % EVERY === 0 || step === setup.steps))
      yield {
        step,
        loss: state.loss,
        train: accuracy(state.params, d.train, d.labels.slice(0, TRAIN)),
        test: accuracy(state.params, d.test, d.labels.slice(TRAIN)),
        params: state.params,
      }
  }
}

/** A fresh cloud of `points` points for the figure, from its own stream, with its label (cycling through the shapes). */
export function exampleCloud(rotate: boolean, k: number, points: number) {
  const all = shapeClouds(keyFromPath(0, 'pointnet/example', rotate ? 'rotated' : 'upright', k), {
    count: 3,
    points,
    noise: 0.06,
    rotate,
  })
  return { cloud: all.clouds[k % 3], label: all.labels[k % 3] }
}

/**
 * One cloud through the trained network: its critical set (indices of the points that win at least one pooled
 * feature, the first point on ties, in increasing order), the pooled feature of any subset of its points, and the
 * class probabilities of a pooled feature.
 */
export function cloudModel(p: Params, cloud: readonly [number, number][]) {
  const perPoint = reshape(features(p, tensor([cloud.map(([x, y]) => [x, y])])), [cloud.length, WIDTH])
  const full = toArray(perPoint) as number[][]
  const pooled = (idx: readonly number[]) =>
    Array.from({ length: WIDTH }, (_, c) => (idx.length > 0 ? Math.max(...idx.map((i) => full[i][c])) : 0))
  const probabilities = (g: readonly number[]) =>
    (toArray(softmax(RHO.apply(p.rho, tensor([[...g]])))) as number[][])[0]
  // The winner of each feature over the points, and the distinct winners.
  const critical = [...new Set(toFlat(argmax(perPoint, 0)))].sort((a, b) => a - b)
  return { critical, pooled, probabilities }
}
