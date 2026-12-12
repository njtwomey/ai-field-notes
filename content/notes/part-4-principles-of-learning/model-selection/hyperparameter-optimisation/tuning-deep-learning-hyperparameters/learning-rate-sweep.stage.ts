/**
 * The learning-rate sweep behind `LearningRateSweep`, in the site's stage worker, composed from omai-engine's training
 * loop: two-moons data (200 training and 1000 validation points, noise sd 0.25), a 2-16-16-1 ReLU network, trained with
 * a constant learning rate by Adam or by SGD with momentum 0.9 on minibatches for a fixed number of steps, once per
 * learning rate and seed (the seed sets the initial weights and the order of the minibatches), and scored by its
 * validation cross-entropy. A run that diverges scores NaN.
 */

import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { fit, mlp } from 'omai-engine/nn'
import { adam, sgd } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { item, reshape } from 'omai-engine/tensor'

export interface SweepInput {
  readonly optimiser: 'adam' | 'sgd'
  readonly rates: readonly number[]
  readonly batch: number
  readonly steps: number
  readonly seeds: number
}

const SEED = 'lr-sweep'

/** The validation cross-entropy of every run: one row per learning rate, one entry per seed. */
export function learningRateSweep(input: SweepInput, progress: (fraction: number) => void): number[][] {
  const train = generate(moons, {
    knobs: { n: 200, noise: 0.25, spacing: 'random' },
    key: keyFromPath(0, SEED, 'train'),
  }).data
  const valid = generate(moons, {
    knobs: { n: 1000, noise: 0.25, spacing: 'random' },
    key: keyFromPath(0, SEED, 'validation'),
  }).data
  const total = input.rates.length * input.seeds
  let done = 0
  return input.rates.map((rate) =>
    Array.from({ length: input.seeds }, (_, s) => {
      const k = s + 1
      const net = mlp([2, 16, 16, 1], { key: keyFromPath(0, SEED, 'init', k) })
      const optimizer =
        input.optimiser === 'adam' ? adam({ learningRate: rate }) : sgd({ learningRate: rate, momentum: 0.9 })
      let loss = NaN
      try {
        const run = fit(net, train, {
          objective: (p, batch, scope) => binaryCrossEntropyWithLogits(reshape(scope.apply(p, batch.x), [-1]), batch.y),
          phases: [{ name: 'train', optimizer, steps: input.steps }],
          batchSize: input.batch,
          key: keyFromPath(0, SEED, 'order', k),
        })
        // fit stops a run whose training loss is not finite as `diverged`, with the weights of the last step loaded.
        if (run.status !== 'diverged')
          loss = item(binaryCrossEntropyWithLogits(reshape(net.forward(valid.x), [-1]), valid.y))
      } catch {
        loss = NaN
      }
      done += 1
      progress(done / total)
      return Number.isFinite(loss) ? loss : NaN
    }),
  )
}
