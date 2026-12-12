/**
 * The chapter's heavy work, run in the site's stage worker: training the small network on a setup (the engine's `fit`
 * with a progress callback), activation maximisation with the top-activating training images, and the cue-conflict
 * test. Inputs and results are plain data; trained parameters cross as `ParamData`.
 */
import type { Callback } from 'omai-engine/nn'
import { fromStorage, reshape, sliceAxis, sum, toFlat, type Value } from 'omai-engine/tensor'
import { activationMaximisation, classScore, layersBetween } from './explain.ts'
import {
  C2,
  cueConflictSets,
  LAYER,
  loadParams,
  type ParamData,
  SHAPE_CLASSES,
  SIZE,
  smallCnn,
  type TrainedCnn,
  trainingSet,
  trainSmallCnn,
  type TrainSetup,
} from './small-cnn.ts'

/** A finished training run, tagged with the setup it was trained on (`JSON.stringify` of the setup). */
export type TrainedRun = TrainedCnn & { setup: string }

/** Train the network on a setup, reporting the share of steps done. */
export function train(setup: TrainSetup, progress: (fraction: number) => void): TrainedRun {
  const report: Callback = {
    name: 'progress',
    onBatchEnd: (ctx) => {
      if (ctx.step % 5 === 0) progress(ctx.step / setup.steps)
    },
  }
  return { ...trainSmallCnn(setup, [report]), setup: JSON.stringify(setup) }
}

/** The centre unit of a conv2 channel: row and column 4 of its 8 × 8 map. */
export const CENTRE = 4

/** What `visualise` is given. */
export type VisualiseInput = {
  setup: TrainSetup
  params: ParamData
  /** `class-<c>` (a class score) or `channel-<k>` (the centre unit of conv2 channel k, before its ReLU). */
  unit: string
  iterations: number
  stepSize: number
  l2: number
  jitter: number
  blur: number
}

/** A training image's response to the unit; for a channel, the place (row, column of the 8 × 8 map) of its largest value. */
export type Scored = { i: number; v: number; r: number; c: number }

/** What `visualise` returns: the ascent's images and unit values per step, and the six training images scoring highest. */
export type Visualisation = { images: number[][]; values: number[]; index: number[]; top: Scored[] }

/**
 * Activation maximisation of a unit of the trained network (normalised steps, L2 penalty, jitter, blur every 4 steps,
 * clip to [0, 1], start N(0.1, 0.05²), seed 3), and the training images that excite the unit most.
 */
export function visualise(input: VisualiseInput, progress: (fraction: number) => void): Visualisation {
  const net = loadParams(smallCnn(SHAPE_CLASSES.length), input.params)
  const [kind, index] = input.unit.split('-')
  const k = Number(index)
  const trunk = layersBetween(net, 0, LAYER.relu2)
  const asImage = (x: Value) => reshape(x, [1, 1, SIZE, SIZE])
  const f =
    kind === 'class'
      ? (x: Value) => classScore(net.forward(asImage(x)) as Value, k)
      : (x: Value) => {
          const a = sliceAxis(trunk(asImage(x)), 1, k, k + 1)
          return sum(sliceAxis(sliceAxis(a, 2, CENTRE, CENTRE + 1), 3, CENTRE, CENTRE + 1))
        }
  const run = activationMaximisation(f, {
    iterations: input.iterations,
    stepSize: input.stepSize,
    l2: input.l2,
    jitter: input.jitter,
    blur: input.blur,
    blurEvery: 4,
    clip: [0, 1],
    init: [0.1, 0.05],
    seed: 3,
  })
  progress(0.9)
  const data = trainingSet(input.setup)
  const n = data.shape.length
  const x = fromStorage(data.x, [n, 1, SIZE, SIZE], 'float64')
  let scored: Scored[]
  if (kind === 'class') {
    const z = toFlat(net.forward(x) as Value)
    const K = SHAPE_CLASSES.length
    scored = Array.from({ length: n }, (_, i) => ({ i, v: z[i * K + k], r: -1, c: -1 }))
  } else {
    const maps = toFlat(trunk(x))
    const side = SIZE / 2
    const hw = side * side
    scored = Array.from({ length: n }, (_, i) => {
      let best = -Infinity
      let at = 0
      for (let p = 0; p < hw; p++) {
        const v = maps[(i * C2 + k) * hw + p]
        if (v > best) [best, at] = [v, p]
      }
      return { i, v: best, r: Math.floor(at / side), c: at % side }
    })
  }
  return { ...run, top: scored.sort((a, b) => b.v - a.v).slice(0, 6) }
}

/** What `cueConflict` returns: the answer on every cue-conflict image and the accuracies on the two control sets. */
export type CueConflictResult = { pred: number[]; matched: number; silhouettes: number }

/** The trained network's answers on the cue-conflict images, and its accuracy on matched and plain images. */
export function cueConflict(params: ParamData, progress: (fraction: number) => void): CueConflictResult {
  const net = loadParams(smallCnn(SHAPE_CLASSES.length), params)
  const sets = cueConflictSets()
  const K = SHAPE_CLASSES.length
  const predict = (d: { x: Float64Array; shape: Int32Array }) => {
    const n = d.shape.length
    const z = toFlat(net.forward(fromStorage(d.x, [n, 1, SIZE, SIZE], 'float64')) as Value)
    return Array.from({ length: n }, (_, i) => {
      let best = 0
      for (let c = 1; c < K; c++) if (z[i * K + c] > z[i * K + best]) best = c
      return best
    })
  }
  const accuracy = (d: { x: Float64Array; shape: Int32Array }) => {
    const p = predict(d)
    return p.filter((v, i) => v === d.shape[i]).length / p.length
  }
  progress(0.5)
  return { pred: predict(sets.conflict), matched: accuracy(sets.matched), silhouettes: accuracy(sets.silhouettes) }
}
