/**
 * The JEM explorer's training run, in the site's stage worker: one classifier f (two hidden layers of 32 SiLU units, K
 * logits) trained twice from the same start on the same minibatches, by softmax cross-entropy alone and by JEM
 * (Grathwohl et al. 2020): cross-entropy plus persistent contrastive divergence on the energy E(x) = −logsumexp f(x),
 * with negatives from a replay buffer refreshed by stochastic-gradient Langevin dynamics. Every tenth of the run a
 * checkpoint holds the logits on a grid, fresh Langevin samples, test accuracy, calibration and how well −E separates
 * test points from out-of-distribution points.
 */
import { grad, valueAndGrad } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { moons, pinwheel } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { expectedCalibrationError, rocAucScore } from 'omai-engine/metrics'
import { mlp, type Params, SiLU } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { foldIn, type Key, keyFromPath, normal, randint, uniform } from 'omai-engine/random'
import {
  add,
  clip,
  item,
  logsumexp,
  mean,
  mul,
  neg,
  softmax,
  square,
  sub,
  sum,
  take,
  tensor,
  type Tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

/** The training sets. */
export type JemDataset = 'moons' | 'pinwheel'

/** What one run needs. */
export interface JemInput {
  readonly dataset: JemDataset
  readonly steps: number
  readonly seed: number
}

/** One checkpoint, plain arrays only. */
export interface JemCheckpoint {
  readonly step: number
  /** The K logits at each grid point, row-major [G², K]: point i·G + j is (gridX[j], gridX[i]). */
  readonly logits: number[]
  /** Langevin samples from p(x) ∝ exp(−E(x)), started from uniform noise (JEM only). */
  readonly samples: number[][]
  readonly accuracy: number
  readonly ece: number
  readonly oodAuroc: number
}

/** One model's run: the cross-entropy and the mean data energy after each update, and the checkpoints. */
export interface JemTrack {
  readonly crossEntropy: number[]
  readonly dataEnergy: number[]
  readonly checkpoints: JemCheckpoint[]
}

/** Both runs, with the training data and the grid. */
export interface JemResult {
  readonly classes: number
  readonly box: number
  readonly gridX: number[]
  readonly data: number[][]
  readonly labels: number[]
  readonly jem: JemTrack
  readonly ce: JemTrack
}

const HIDDEN = 32
const BATCH = 64
const RATE = 0.001
const LANGEVIN_STEPS = 20
const LANGEVIN_STEP = 0.02
const NOISE = Math.sqrt(2 * LANGEVIN_STEP)
const REINITIALISE = 0.05
const BUFFER = 1000
const REGULARISATION = 0.1
const GRID = 36
const CHECKPOINTS = 10
const SAMPLES = 150
const SAMPLE_STEPS = 40

/** The labelled training or test set. */
function dataset(name: JemDataset, n: number, part: string) {
  const key = keyFromPath(0, 'jem', name, part)
  return name === 'moons'
    ? generate(moons, { knobs: { n, noise: 0.1 }, key })
    : generate(pinwheel, { knobs: { n, arms: 2, noise: 0.05 }, key })
}

/** Trains a cross-entropy classifier and a JEM classifier side by side; returns both tracks. */
export function trainJem(input: JemInput, progress: (fraction: number) => void): JemResult {
  const train = dataset(input.dataset, 300, 'train')
  const test = dataset(input.dataset, 100, 'test')
  const x = train.data.x as Tensor
  const y = train.data.y as Tensor
  const testX = test.data.x as Tensor
  const testY = toFlat(test.data.y)
  const ood = normal(keyFromPath(0, 'jem', input.dataset, 'ood'), [100, 2])
  const K = train.data.classes.length
  const points = toArray(x) as number[][]
  const n = points.length

  const extent = Math.max(...points.flat().map(Math.abs))
  const bound = 1.2 * extent
  const box = Math.ceil(extent * 1.3 * 2) / 2
  const gridX = Array.from({ length: GRID }, (_, i) => -box + ((i + 0.5) * 2 * box) / GRID)
  const grid = tensor(gridX.flatMap((gy) => gridX.map((gx) => [gx, gy])))

  const key = (...path: (string | number)[]) => keyFromPath(0, 'jem', input.seed, ...path)
  const net = mlp([2, HIDDEN, HIDDEN, K], { activation: () => new SiLU(), key: key('init') })
  const logits = (p: Params, v: Value): Value => net.apply(p, v)
  const energy = (p: Params, v: Value): Value => neg(logsumexp(logits(p, v), -1))
  const fresh = (k: Key, m: number) => uniform(k, [m, 2], { low: -bound, high: bound })

  /** SGLD on p(x) ∝ exp(−E(x)): x ← x − h ∇E(x) + √(2h) ξ, kept inside the box. */
  const langevin = (p: Params, start: Value, steps: number, k: Key): Value => {
    const dE = grad((v: Value) => sum(energy(p, v)))
    let v = start
    for (let t = 0; t < steps; t++) {
      const step = add(sub(v, mul(dE(v), LANGEVIN_STEP)), mul(normal(foldIn(k, t), v.shape), NOISE))
      v = clip(step, -bound, bound)
    }
    return v
  }

  const checkpoint = (p: Params, step: number, sample: boolean, k: Key): JemCheckpoint => {
    const testLogits = logits(p, testX)
    const predicted = toArray(testLogits) as number[][]
    const right = predicted.filter((r, i) => r.indexOf(Math.max(...r)) === testY[i]).length
    // −E as a score that should be higher on test points than on out-of-distribution points.
    const score = [...toFlat(neg(energy(p, testX))), ...toFlat(neg(energy(p, ood)))]
    const isTest = score.map((_, i) => (i < testY.length ? 1 : 0))
    return {
      step,
      logits: Array.from(toFlat(logits(p, grid))),
      samples: sample
        ? (toArray(langevin(p, fresh(foldIn(k, 0), SAMPLES), SAMPLE_STEPS, foldIn(k, 1))) as number[][])
        : [],
      accuracy: right / testY.length,
      ece: expectedCalibrationError(testY, softmax(testLogits, -1), { nBins: 10 }).estimate.value,
      oodAuroc: rocAucScore(isTest, score).estimate.value,
    }
  }

  const optimizer = adam({ learningRate: RATE })
  type Run = {
    params: Params
    opt: ReturnType<typeof optimizer.init>
    track: { ce: number[]; de: number[]; shots: JemCheckpoint[] }
  }
  const start = net.params
  const runs: Record<'ce' | 'jem', Run> = {
    ce: { params: start, opt: optimizer.init(start), track: { ce: [], de: [], shots: [] } },
    jem: { params: start, opt: optimizer.init(start), track: { ce: [], de: [], shots: [] } },
  }
  // The replay buffer of JEM's negatives, started from uniform noise.
  let buffer = toArray(fresh(key('buffer'), BUFFER)) as number[][]
  const every = Math.max(1, Math.round(input.steps / CHECKPOINTS))
  for (const name of ['ce', 'jem'] as const)
    runs[name].track.shots.push(checkpoint(start, 0, name === 'jem', key('checkpoint', 0)))

  for (let step = 1; step <= input.steps; step++) {
    const k = key('step', step)
    // The same minibatch for both models.
    const rows = toFlat(randint(foldIn(k, 0), [BATCH], 0, n))
    const bx = take(x, rows, 0)
    const by = take(y, rows, 0)
    // JEM's negatives: a batch from the buffer, 5% restarted from noise, moved by Langevin under the current model.
    const slots = toFlat(randint(foldIn(k, 1), [BATCH], 0, BUFFER))
    const restart = toFlat(uniform(foldIn(k, 2), [BATCH]))
    const noise = toArray(fresh(foldIn(k, 3), BATCH)) as number[][]
    const begin = tensor(slots.map((s, i) => (restart[i] < REINITIALISE ? noise[i] : buffer[s])))
    const negatives = langevin(runs.jem.params, begin, LANGEVIN_STEPS, foldIn(k, 4))
    const moved = toArray(negatives) as number[][]
    buffer = buffer.slice()
    slots.forEach((s, i) => (buffer[s] = moved[i]))

    for (const name of ['ce', 'jem'] as const) {
      const run = runs[name]
      // The cross-entropy and mean data energy on this batch, before the update.
      run.track.ce.push(item(crossEntropy(logits(run.params, bx), by)))
      run.track.de.push(item(mean(energy(run.params, bx))))
      const { grad: g } = valueAndGrad((p: Params) => {
        const ce = crossEntropy(logits(p, bx), by)
        const ePos = energy(p, bx)
        if (name === 'ce') return ce
        // Contrastive divergence: lower the energy of data, raise it at the negatives, with a penalty on its size.
        const eNeg = energy(p, negatives)
        const cd = sub(mean(ePos), mean(eNeg))
        const reg = mul(add(mean(square(ePos)), mean(square(eNeg))), REGULARISATION)
        return add(ce, add(cd, reg))
      })(run.params)
      const { updates, state } = optimizer.update(g, run.opt, run.params)
      run.params = applyUpdates(run.params, updates) as Params
      run.opt = state
      if (step % every === 0 || step === input.steps)
        run.track.shots.push(checkpoint(run.params, step, name === 'jem', key('checkpoint', step)))
    }
    progress(step / input.steps)
  }
  const track = (r: Run): JemTrack => ({
    crossEntropy: r.track.ce,
    dataEnergy: r.track.de,
    checkpoints: r.track.shots,
  })
  return {
    classes: K,
    box,
    gridX,
    data: points,
    labels: Array.from(toFlat(y)),
    jem: track(runs.jem),
    ce: track(runs.ce),
  }
}
