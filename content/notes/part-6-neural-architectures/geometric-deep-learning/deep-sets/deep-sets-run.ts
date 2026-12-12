/**
 * The training run behind the Deep Sets figure: the same φ–ρ network trained three times, once per pooling (sum, mean,
 * max), on sets of 1 to 10 numbers, then tested on sets of 1 to 30. The layers, the loss, the optimiser and the pooling
 * are omai calls; the number sets are composed from omai's keyed uniform draws (_shared/synthetic.ts).
 */
import { mse } from 'omai-engine/losses'
import {
  functional,
  mlp,
  ReLU,
  Sequential,
  setPool,
  type Params as ModuleParams,
  type SetReduction,
} from 'omai-engine/nn'
import { adam, minimizer } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import {
  add,
  fromStorage,
  item,
  mean,
  mul,
  reshape,
  sqrt,
  square,
  std,
  sub,
  tensor,
  toFlat,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { numberSets, type SetTarget } from '../_shared/synthetic'

export type { SetTarget }
/** How a set is pooled: the sum, the mean or the elementwise maximum of its elements. */
export type SetPooling = SetReduction

export const POOLINGS: readonly SetPooling[] = ['sum', 'mean', 'max']
/** Training sets have 1 to 10 elements; test sets 1 to 30. */
export const TRAIN_MIN = 1
export const TRAIN_MAX = 10
export const TEST_MAX = 30
export const TRAIN_SETS = 64
export const TEST_PER_SIZE = 20
/** Width of φ's hidden layer and of the pooled vector, and of ρ's hidden layer. */
const WIDTH = 16
/** Optimiser steps between checkpoints. */
const EVERY = 50

export type Setup = { target: SetTarget; steps: number; rate: number; seed: number }
export type Checkpoint = {
  step: number
  /** Training loss on standardised targets, per pooling. */
  loss: Record<SetPooling, number>
  /** Root-mean-square test error at each set size 1..TEST_MAX, per pooling. */
  rmse: Record<SetPooling, number[]>
  /** Test predictions at each set size (TEST_PER_SIZE each), per pooling. */
  predictions: Record<SetPooling, number[][]>
}

/** φ: one number to WIDTH features through a hidden ReLU layer, with a ReLU on the output; ρ: WIDTH to 1. */
const PHI = functional(new Sequential(mlp([1, WIDTH, WIDTH]), new ReLU()))
const RHO = functional(mlp([WIDTH, WIDTH, 1]))
type Params = { phi: ModuleParams; rho: ModuleParams }

/** Sets padded to a common size: the elements `[B, K, 1]` (zeros past a set's size) and the validity mask `[B, K]`. */
type PaddedSets = { x: Tensor; mask: Tensor }

/** Pack sets of numbers into one padded batch (layout only: each element in its own row, padding masked out). */
function padSets(sets: readonly (readonly number[])[]): PaddedSets {
  const B = sets.length
  const K = Math.max(1, ...sets.map((s) => s.length))
  const x = new Float64Array(B * K)
  const mask = new Uint8Array(B * K)
  sets.forEach((s, b) =>
    s.forEach((v, k) => {
      x[b * K + k] = v
      mask[b * K + k] = 1
    }),
  )
  return { x: fromStorage(x, [B, K, 1], 'float64'), mask: fromStorage(mask, [B, K], 'bool') }
}

const TRAIN = numberSets(keyFromPath(0, 'deep-sets/train'), {
  count: TRAIN_SETS,
  minSize: TRAIN_MIN,
  maxSize: TRAIN_MAX,
})
const TRAIN_BATCH = padSets(TRAIN.sets)
/** For each test size n, TEST_PER_SIZE sets of exactly n numbers. */
export const TEST = Array.from({ length: TEST_MAX }, (_, i) =>
  numberSets(keyFromPath(0, 'deep-sets/test', i + 1), { count: TEST_PER_SIZE, minSize: i + 1, maxSize: i + 1 }),
)
const TEST_BATCHES = TEST.map((t) => padSets(t.sets))

/** ρ(pool(φ(x))) for a padded batch: φ on every element row, the masked pool, then ρ; output `[B]`. */
function predict(p: Params, b: PaddedSets, pooling: SetPooling): Value {
  const [B, K] = b.mask.shape
  const h = reshape(PHI.apply(p.phi, reshape(b.x, [B * K, 1])), [B, K, WIDTH])
  return reshape(RHO.apply(p.rho, setPool(h, b.mask, pooling)), [B])
}

/** Full-batch Adam for each pooling in turn, one step each per round, with a test sweep every few steps. */
export function* deepSetsRun(setup: Setup): Generator<Checkpoint> {
  const y = tensor(TRAIN.targets[setup.target])
  const centre = item(mean(y))
  const spread = item(std(y)) || 1
  const yTrain = mul(sub(y, centre), 1 / spread)
  // The same start for every pooling: the initial weights depend on the seed only.
  const start: Params = {
    phi: PHI.init(keyFromPath(0, 'deep-sets/init', setup.seed, 'phi')),
    rho: RHO.init(keyFromPath(0, 'deep-sets/init', setup.seed, 'rho')),
  }
  const runs = POOLINGS.map((pooling) =>
    iterate(
      minimizer(
        (p) => mse(predict(p as Params, TRAIN_BATCH, pooling), yTrain),
        start,
        adam({ learningRate: setup.rate }),
      ),
      { maxSteps: setup.steps },
    ),
  )
  const state = POOLINGS.map(() => null as null | { params: Params; loss: number })
  const checkpoint = (step: number): Checkpoint => {
    const rec = <T>(f: (k: number, pooling: SetPooling) => T) =>
      Object.fromEntries(POOLINGS.map((q, k) => [q, f(k, q)])) as Record<SetPooling, T>
    const predictions = rec((k, q) =>
      TEST_BATCHES.map((b) => Array.from(toFlat(add(mul(predict(state[k]!.params, b, q), spread), centre)))),
    )
    return {
      step,
      loss: rec((k) => state[k]!.loss),
      predictions,
      rmse: rec((_, q) =>
        predictions[q].map((pred, i) => item(sqrt(mean(square(sub(pred, TEST[i].targets[setup.target])))))),
      ),
    }
  }
  for (let step = 0; step <= setup.steps; step++) {
    runs.forEach((it, k) => {
      const next = it.next()
      if (!next.done && Number.isFinite(next.value.state.value))
        state[k] = { params: next.value.state.params as Params, loss: next.value.state.value }
    })
    if (step % EVERY === 0 || step === setup.steps) yield checkpoint(step)
  }
}
