/**
 * Contrastive learning of window embeddings from temporal neighbours (time-series-representation-learning figure), in
 * the manner of temporal neighbourhood coding and T-Loss: an omai-engine `mlp` encoder maps a window of the series to a
 * vector, and `infoNce` with in-batch negatives treats a window and another window starting at most `neighbourhood`
 * steps away as a positive pair, and windows at random other times as negatives. No regime labels are used in training.
 * On a held-out series, windows every 4 steps are embedded and a nearest-centroid probe for the regime is scored by
 * leave-one-out, next to the same probe on the raw windows, on each window's mean and standard deviation, and on the
 * untrained encoder.
 */

import { valueAndGrad } from 'omai-engine/autodiff'
import { infoNce } from 'omai-engine/losses'
import { functional, mlp, type Params } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { tensor, toArray, type Value } from 'omai-engine/tensor'
import { uniformStream } from './corpora'
import { nearestCentroidAccuracy, principalPlane } from './geometry'
import { oscillatorRegimes } from './regimes'

export interface NeighbourhoodInput {
  /** The largest offset, in steps, between the starts of a positive pair of windows. */
  readonly neighbourhood: number
  readonly meanDuration: number
  readonly noise: number
  readonly steps: number
  readonly seed: number
}

export interface NeighbourhoodResult {
  /** The first 600 steps of the held-out series and its regimes. */
  readonly series: number[]
  readonly regimes: number[]
  /** The held-out windows: start step, regime at the window's end, learned and raw embeddings in two dimensions. */
  readonly starts: number[]
  readonly windowRegime: number[]
  readonly learnedPlane: number[][]
  readonly rawPlane: number[][]
  /** Leave-one-out nearest-centroid accuracy of the regime. */
  readonly accuracy: { learned: number; raw: number; meanStd: number; untrained: number; majority: number }
  /** The training loss every 10 steps. */
  readonly losses: number[]
}

const WINDOW = 24
const HIDDEN = 64
const DIMENSION = 8
const BATCH = 64
const TEMPERATURE = 0.1
const RATE = 0.005
const TRAIN_LENGTH = 6000
const TEST_LENGTH = 2400
const STRIDE = 4

export function neighbourhoodContrast(
  input: NeighbourhoodInput,
  progress: (fraction: number) => void,
): NeighbourhoodResult {
  const train = oscillatorRegimes(TRAIN_LENGTH, input.meanDuration, input.noise, input.seed, 0)
  const test = oscillatorRegimes(TEST_LENGTH, input.meanDuration, input.noise, input.seed, 1)
  const windowAt = (x: readonly number[], s: number) => x.slice(s, s + WINDOW)
  const encoder = functional(mlp([WINDOW, HIDDEN, DIMENSION]))
  let params: Params = encoder.init(keyFromPath(input.seed, 73))
  const untrained = params
  const optimiser = adam({ learningRate: RATE })
  let state = optimiser.init(params)
  const u = uniformStream(input.seed, 74)
  const w = Math.max(1, Math.round(input.neighbourhood))
  const last = TRAIN_LENGTH - WINDOW
  const losses: number[] = []
  for (let step = 0; step < input.steps; step++) {
    const anchors: number[][] = []
    const positives: number[][] = []
    for (let b = 0; b < BATCH; b++) {
      const s = Math.min(last, Math.floor(u() * (last + 1)))
      const offset = 1 + Math.min(w - 1, Math.floor(u() * w))
      const t = u() < 0.5 ? s - offset : s + offset
      anchors.push(windowAt(train.x, s))
      positives.push(windowAt(train.x, Math.max(0, Math.min(last, t))))
    }
    const a = tensor(anchors)
    const p = tensor(positives)
    const loss = (q: Params): Value => infoNce(encoder.apply(q, a), encoder.apply(q, p), { temperature: TEMPERATURE })
    const { value, grad } = valueAndGrad(loss)(params)
    const update = optimiser.update(grad, state, params)
    state = update.state
    params = applyUpdates(params, update.updates) as Params
    if (step % 10 === 0) losses.push((toArray(value) as number) ?? Number.NaN)
    if (step % 25 === 0) progress((0.9 * step) / Math.max(1, input.steps))
  }

  const starts: number[] = []
  for (let s = 0; s + WINDOW <= TEST_LENGTH; s += STRIDE) starts.push(s)
  const windows = starts.map((s) => windowAt(test.x, s))
  const windowRegime = starts.map((s) => test.regime[s + WINDOW - 1] as number)
  // Keep windows that lie inside one regime, so each has a single true label.
  const pure = starts.map((s, i) => test.regime.slice(s, s + WINDOW).every((r) => r === windowRegime[i]))
  const embed = (q: Params) =>
    (toArray(encoder.apply(q, tensor(windows))) as number[][]).map((r) => {
      const n = Math.hypot(...r)
      return r.map((x) => (n > 0 ? x / n : 0))
    })
  const learned = embed(params)
  const meanStd = windows.map((win) => {
    const m = win.reduce((a, b) => a + b, 0) / win.length
    return [m, Math.sqrt(win.reduce((a, b) => a + (b - m) ** 2, 0) / win.length)]
  })
  const keep = <T>(rows: readonly T[]) => rows.filter((_, i) => pure[i])
  const labels = keep(windowRegime)
  const counts = [0, 1, 2].map((r) => labels.filter((x) => x === r).length)
  progress(1)
  return {
    series: test.x.slice(0, 600),
    regimes: test.regime.slice(0, 600),
    starts,
    windowRegime,
    learnedPlane: principalPlane(learned),
    rawPlane: principalPlane(windows),
    accuracy: {
      learned: nearestCentroidAccuracy(keep(learned), labels),
      raw: nearestCentroidAccuracy(keep(windows), labels),
      meanStd: nearestCentroidAccuracy(keep(meanStd), labels),
      untrained: nearestCentroidAccuracy(keep(embed(untrained)), labels),
      majority: Math.max(...counts) / Math.max(1, labels.length),
    },
    losses,
  }
}
