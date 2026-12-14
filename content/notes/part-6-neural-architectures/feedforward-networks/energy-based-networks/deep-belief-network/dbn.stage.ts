/**
 * The deep belief network figure's run, in the stage worker, composed from omai-engine calls: noisy 5 × 7 digits
 * (the font from `digitFont`, pixels flipped and jittered by keyed draws), half held out for testing; a stack of RBMs
 * trained greedily by `contrastiveDivergenceAlgorithm` (CD-k on minibatches of 10, about ten checkpoints per layer with the
 * layer-1 weights and ancestral samples); then a sigmoid classifier fine-tuned with `fit` (Adam, full batch) on a few
 * labels per digit, from the stacked weights and from small random weights.
 */

import { xy } from 'omai-engine/data'
import { digitFont } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { fit, mlp, Sigmoid } from 'omai-engine/nn'
import {
  type CdState,
  contrastiveDivergenceAlgorithm,
  RBM,
  rbmGibbs,
  rbmHiddenProbabilities,
  rbmParamsOf,
  rbmVisibleMean,
  sampleBinary,
} from 'omai-engine/nn/blocks'
import { adam } from 'omai-engine/optim'
import { foldIn, Generator, type Key, keyFromPath } from 'omai-engine/random'
import { argmax, tensor, toFlat, transpose, type Value, zeros } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The run's input. */
export type DbnInput = { layers: number[]; epochs: number; flip: number; labelsPerClass: number }

/** One checkpoint of pretraining: the layer being trained, its epoch, the layer-1 weights [35, H1] and the samples. */
export type DbnCheckpoint = { layer: number; epoch: number; weights: number[]; samples: number[] }

/** The run: reconstruction error per layer by epoch (NaN at epoch 0), the checkpoints and the fine-tune curves. */
export type DbnRun = {
  input: DbnInput
  sizes: number[]
  reconstructionError: number[][]
  checkpoints: DbnCheckpoint[]
  fineTune: { pretrained: number[]; random: number[]; labelled: number; test: number }
}

const D = 35
const PER_CLASS = 15
const NOISE = 0.1
const BATCH = 10
const SAMPLES = 8
const SAMPLE_STEPS = 30
const FINE_TUNE_EPOCHS = 30

/** perClass noisy copies of each digit: each pixel flipped with probability flip, plus N(0, 0.1²), clipped to [0, 1]. */
function noisyDigits(flip: number): { x: number[][]; y: number[] } {
  const font = toFlat(digitFont())
  const x: number[][] = []
  const y: number[] = []
  for (let d = 0; d < 10; d++)
    for (let k = 0; k < PER_CLASS; k++) {
      const g = new Generator(keyFromPath(0, 'dbn-digit', d, k))
      const u = toFlat(g.uniform([D]))
      const e = toFlat(g.normal([D]))
      x.push(
        Array.from({ length: D }, (_, p) => {
          const v = u[p] < flip ? 1 - font[d * D + p] : font[d * D + p]
          return Math.min(1, Math.max(0, v + NOISE * e[p]))
        }),
      )
      y.push(d)
    }
  return { x, y }
}

type RbmParams = ReturnType<typeof rbmParamsOf>

/** Ancestral samples: Gibbs sampling in the top RBM from random visible states, then one pass down the stack. */
function sampleStack(stack: RbmParams[], key: Key): number[] {
  const top = stack[stack.length - 1]
  const width = (top['weight'] as Value).shape[0] ?? 1
  const half = tensor(Array.from({ length: SAMPLES }, () => new Array<number>(width).fill(0.5)))
  const start = sampleBinary(foldIn(key, 0), half)
  const chain = rbmGibbs(top, start, SAMPLE_STEPS, foldIn(key, 1))
  let h: Value = stack.length === 1 ? chain.visibleMean : chain.visible
  for (let l = stack.length - 2; l >= 0; l--) {
    const p = rbmVisibleMean(stack[l], h)
    h = l === 0 ? p : sampleBinary(foldIn(key, 2 + l), p)
  }
  return toFlat(h)
}

export function dbnRun(input: DbnInput, progress: (fraction: number) => void): DbnRun {
  const { layers, epochs, flip, labelsPerClass } = input
  const data = noisyDigits(flip)
  const n = data.y.length
  const su = toFlat(new Generator(keyFromPath(0, 'dbn-split')).uniform([n]))
  const shuffled = Array.from({ length: n }, (_, r) => r).sort((a, b) => su[a] - su[b])
  const nTest = Math.round(0.5 * n)
  const testRows = shuffled.slice(0, nTest)
  const trainRows = shuffled.slice(nTest)

  const run: DbnRun = {
    input,
    sizes: [...layers],
    reconstructionError: layers.map(() => [Number.NaN]),
    checkpoints: [],
    fineTune: { pretrained: [], random: [], labelled: 0, test: nTest },
  }
  const trained: RbmParams[] = []
  const every = Math.max(1, Math.round(epochs / 10))
  const checkpoint = (layer: number, epoch: number, current: RbmParams) => {
    run.checkpoints.push({
      layer,
      epoch,
      weights: toFlat((trained[0] ?? current)['weight'] as Value),
      samples: sampleStack([...trained, current], keyFromPath(0, 'dbn-samples', layer, epoch)),
    })
  }

  let rows: Value = tensor(trainRows.map((r) => data.x[r]))
  const perEpoch = Math.ceil(trainRows.length / BATCH)
  const work = layers.length * epochs * perEpoch + 2 * FINE_TUNE_EPOCHS
  let done = 0
  for (let l = 0; l < layers.length; l++) {
    const width = l === 0 ? D : layers[l - 1]
    const algorithm = contrastiveDivergenceAlgorithm(rows, {
      hidden: layers[l],
      k: 1,
      learningRate: 0.1,
      batchSize: BATCH,
      std: 0.1,
    })
    let err = 0
    let last: CdState | undefined
    for (const { t, state } of iterate(algorithm, { seed: 1 + l, maxSteps: epochs * perEpoch })) {
      last = state
      if (t === 0) {
        checkpoint(l, 0, rbmParamsOf(state))
        continue
      }
      // The engine reports the mean over units; the chart shows the squared error summed over a row's units.
      err += (state.reconstructionError * width) / perEpoch
      if (t % perEpoch === 0) {
        const e = t / perEpoch
        run.reconstructionError[l].push(err)
        err = 0
        if (e % every === 0 || e === epochs) checkpoint(l, e, rbmParamsOf(state))
        done += perEpoch
        progress(done / work)
      }
    }
    if (last === undefined) break
    const model = rbmParamsOf(last)
    trained.push(model)
    rows = rbmHiddenProbabilities(model, rows)
  }

  // Fine-tune: the first labelsPerClass training rows of each digit, scored on the held-out rows.
  const taken = new Array<number>(10).fill(0)
  const labelled = trainRows.filter((r) => taken[data.y[r]] < labelsPerClass && ++taken[data.y[r]] > 0)
  run.fineTune.labelled = labelled.length
  const labelledX = labelled.map((r) => data.x[r])
  const labelledY = labelled.map((r) => data.y[r])
  const xt = tensor(testRows.map((r) => data.x[r]))
  const yt = testRows.map((r) => data.y[r])
  const sizes = [D, ...layers]
  const H = layers[layers.length - 1]
  const head = new RBM(H, 10, { std: 0.1, key: keyFromPath(0, 'dbn-head') }).params
  const layerParams = (stack: RbmParams[]) => {
    const p: Record<string, { weight: Value; bias: Value }> = {}
    stack.forEach((m, l) => {
      p[String(2 * l)] = { weight: transpose(m['weight'] as Value), bias: m['hbias'] as Value }
    })
    p[String(2 * stack.length)] = { weight: transpose(head['weight'] as Value), bias: zeros([10]) }
    return p
  }
  const randomStack = layers.map(
    (h, l) => new RBM(sizes[l], h, { std: 0.1, key: keyFromPath(0, 'dbn-random', l) }).params,
  )
  const accuracy = (logits: Value) => {
    const guess = toFlat(argmax(logits, 1))
    return guess.reduce((a, g, i) => a + (g === yt[i] ? 1 : 0), 0) / yt.length
  }
  const tune = (stack: RbmParams[]) => {
    const net = mlp(sizes.concat(10), { activation: () => new Sigmoid() })
    net.setParams(layerParams(stack))
    const result = fit(net, xy(labelledX, labelledY), {
      loss: (logits, target) => crossEntropy(logits, target),
      optimizer: adam({ learningRate: 0.01 }),
      epochs: FINE_TUNE_EPOCHS,
      readouts: { accuracy: { every: 1, read: (_p, scope) => accuracy(scope.apply(xt)) } },
    })
    done += FINE_TUNE_EPOCHS
    progress(done / work)
    return (result.readouts['accuracy'] ?? []).map((r) => Number(r.value))
  }
  run.fineTune.pretrained = tune(trained)
  run.fineTune.random = tune(randomStack)
  return run
}
