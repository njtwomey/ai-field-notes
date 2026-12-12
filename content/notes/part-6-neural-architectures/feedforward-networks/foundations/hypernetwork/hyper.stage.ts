/**
 * The training run of the hypernetwork figure, in the stage worker. Tasks are sine curves y = a sin(x + φ) with
 * amplitude a in [0.5, 2] and phase φ in [0, π]. A hypernetwork (`_shared/hypernetwork`, an omai-engine `mlp`) maps the
 * task (a, φ) to the 49 weights of a 1-16-1 tanh regressor and is trained with `fit`, by minibatch Adam on the
 * squared error of the generated regressors at points of the training tasks. For comparison a single perceptron that
 * reads (a, φ, x) together is trained on the same rows.
 */

import { xy } from 'omai-engine/data'
import { mse } from 'omai-engine/losses'
import { fit, mlp, Tanh } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { sliceAxis, tensor, toArray, toFlat } from 'omai-engine/tensor'
import { applyGenerated, flatParams, hyperNetwork, targetLayout } from '../_shared/hypernetwork'
import { AMPLITUDE, CONCAT, condition, HIDDEN, PHASE, TARGET, X_RANGE } from './sine-tasks'

export type HyperInput = { tasks: number; points: number; steps: number; rate: number; seed: number }

export type HyperRun = {
  input: HyperInput
  tasks: { a: number[]; phase: number[] }
  hyper: number[]
  concat: number[]
  losses: { hyper: number[]; concat: number[] }
  test: { hyper: number; concat: number }
}

/** Rows (scaled a, scaled φ, x) and targets a sin(x + φ) for `count` random tasks of `points` random inputs each. */
function sample(seed: number, part: number, count: number, points: number) {
  const g = new Generator(keyFromPath(seed, 61, part))
  const a = toFlat(g.uniform([count], AMPLITUDE[0], AMPLITUDE[1]))
  const phase = toFlat(g.uniform([count], PHASE[0], PHASE[1]))
  const xs = toArray(g.uniform([count, points], X_RANGE[0], X_RANGE[1])) as number[][]
  const rows: number[][] = []
  const ys: number[][] = []
  for (let t = 0; t < count; t++)
    for (const x of xs[t]) {
      rows.push([...condition(a[t], phase[t]), x])
      ys.push([a[t] * Math.sin(x + phase[t])])
    }
  return { a, phase, rows, ys }
}

export function hyperRun(input: HyperInput, progress: (fraction: number) => void): HyperRun {
  const { tasks, points, steps, rate, seed } = input
  const train = sample(seed, 0, tasks, points)
  const test = sample(seed, 1, 100, 20)
  const data = xy(train.rows, train.ys)
  const layout = targetLayout(TARGET)
  const options = { optimizer: adam({ learningRate: rate }), epochs: 1, batchSize: 256, key: keyFromPath(seed, 62) }
  const batches = Math.ceil(train.rows.length / 256)
  const epochs = Math.max(1, Math.round(steps / batches))

  const hyper = hyperNetwork(2, HIDDEN, layout, keyFromPath(seed, 63))
  const hyperFit = fit(hyper, data, {
    ...options,
    epochs,
    objective: (p, batch, scope) => {
      const weights = scope.apply(p, sliceAxis(batch.x, 1, 0, 2))
      return mse(applyGenerated(layout, weights, sliceAxis(batch.x, 1, 2, 3)), batch.y)
    },
  })
  progress(0.6)
  const concat = mlp(CONCAT, { activation: () => new Tanh(), key: keyFromPath(seed, 64) })
  const concatFit = fit(concat, data, { ...options, epochs, loss: (p, t) => mse(p, t) })
  progress(1)

  const rows = tensor(test.rows)
  const targets = tensor(test.ys)
  const hyperTest = toFlat(
    mse(applyGenerated(layout, hyper.forward(sliceAxis(rows, 1, 0, 2)), sliceAxis(rows, 1, 2, 3)), targets),
  )[0]
  const concatTest = toFlat(mse(concat.forward(rows), targets))[0]
  return {
    input,
    tasks: { a: train.a, phase: train.phase },
    hyper: flatParams(hyper),
    concat: flatParams(concat),
    losses: { hyper: [...hyperFit.losses], concat: [...concatFit.losses] },
    test: { hyper: hyperTest, concat: concatTest },
  }
}
