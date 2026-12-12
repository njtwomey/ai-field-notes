/**
 * The JEM showcase's training run, composed from omai-engine calls (a figure-specific run): one classifier f (an MLP
 * with two SiLU layers and K logits) trained twice from the same start on the same minibatches, by softmax
 * cross-entropy alone and by JEM (Grathwohl et al. 2020): cross-entropy plus persistent contrastive divergence on the
 * energy E(x) = −logsumexp f(x), with negatives from a replay buffer refreshed by stochastic-gradient Langevin dynamics.
 * About twelve checkpoints hold each model's logits on a grid, its flat parameters (for the probe), Langevin samples of
 * p(x) and of each p(x | y), test accuracy, calibration (`expectedCalibrationError`), and how well −E separates test
 * points from a far shell (`rocAucScore`). Plain arrays only, so the run crosses from the worker as it is.
 */
import { grad, valueAndGrad } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { blobs, moons, ringDensity } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { expectedCalibrationError, rocAucScore } from 'omai-engine/metrics'
import { mlp, SiLU, type Module, type Params } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, randint, uniform, type Key } from 'omai-engine/random'
import {
  add,
  clip,
  logsumexp,
  mean,
  mul,
  neg,
  ravel,
  sliceAxis,
  softmax,
  square,
  sub,
  sum,
  take,
  tensor,
  toArray,
  toFlat,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'

export type JemData = 'moons' | 'blobs' | 'rings' | 'four'

/** What one run needs (plain data, so it crosses to the worker). */
export interface JemInput {
  readonly data: JemData
  readonly hidden: number
  readonly steps: number
  readonly seed: number
  readonly langevinSteps: number
  readonly langevinStepSize: number
  readonly reinitialise: number
  readonly regularisation: number
}

/** One checkpoint of one model. */
export interface JemCheckpoint {
  readonly step: number
  /** The flat parameters (`ravel` order), to evaluate the model at the probe. */
  readonly params: number[]
  /** The K logits at each grid point, [G²][K]: point i·G + j is (gridX[j], gridX[i]). */
  readonly logits: number[][]
  /** Langevin samples of p(x) ∝ exp(−E(x)) started uniform on the box. */
  readonly samples: number[][]
  /** Langevin samples of each p(x | y) ∝ exp f(x)[y]. */
  readonly conditional: number[][][]
  readonly accuracy: number
  readonly ece: number
  readonly oodAuroc: number
  /** E(x) at the test points and at the far shell. */
  readonly testEnergy: number[]
  readonly oodEnergy: number[]
}

/** Both runs, with the training data, the grid and the true log density there. */
export interface JemRun {
  readonly input: JemInput
  readonly classes: number
  readonly box: number
  readonly gridX: number[]
  readonly trueLogDensity: number[] | null
  readonly data: number[][]
  readonly labels: number[]
  readonly crossEntropy: JemCheckpoint[]
  readonly jem: JemCheckpoint[]
}

const BATCH = 64
const RATE = 1e-3
const BUFFER = 1000
const GRID = 40
const CHECKPOINTS = 12
const SAMPLES = 150
const SAMPLE_STEPS = 40

/** A labelled draw of the dataset (the test set is a second draw), with the exact log density. */
function dataset(name: JemData, key: Key) {
  if (name === 'rings') {
    // Two rings of radius 0.6 and 1.5 with radial noise 0.12, equal mass on each.
    const density = ringDensity({ radii: [0.6, 1.5], sigma: 0.12 })
    const s = density.sample(key, 400)
    return { x: s.x as Value, y: [...s.component], logProb: (v: Value) => density.logProb(v) }
  }
  const d =
    name === 'moons'
      ? generate(moons, { knobs: { n: 400, noise: 0.1, spacing: 'random' }, key })
      : generate(blobs, {
          knobs:
            name === 'blobs'
              ? { n: 450, centers: 3, clusterStd: 0.35, layout: 'polygon', separation: 4 }
              : { n: 480, centers: 4, clusterStd: 0.3, layout: 'polygon', separation: 4 },
          key,
        })
  return { x: d.data.x as Value, y: toFlat(d.data.y).map((v) => Math.round(v)), logProb: d.truth.logProb }
}

/** Points uniform on the annulus 3 ≤ ‖x‖ ≤ 4 (area-uniform radius), far from every dataset. */
function shell(key: Key, n: number): Tensor {
  const u = toFlat(uniform(foldIn(key, 0), [n]))
  const v = toFlat(uniform(foldIn(key, 1), [n]))
  return tensor(
    u.map((a, i) => {
      const r = Math.sqrt(9 + 7 * a)
      const th = 2 * Math.PI * (v[i] ?? 0)
      return [r * Math.cos(th), r * Math.sin(th)]
    }),
  )
}

/** The classifier of a run: 2 → hidden → hidden → K, SiLU. */
export const classifierNet = (hidden: number, K: number, key: Key = keyFromPath(0, 'lab-jem-template')): Module =>
  mlp([2, hidden, hidden, K], { activation: () => new SiLU(), key })

/** Train both models; yields the share done and returns the run. */
export function* jemRun(input: JemInput): Generator<number, JemRun> {
  const root = keyFromPath(input.seed, 'lab-jem', input.data)
  const train = dataset(input.data, foldIn(root, 0))
  const test = dataset(input.data, foldIn(root, 1))
  const ood = shell(foldIn(root, 2), 200)
  const x = train.x
  const y = tensor(train.y)
  const testY = test.y
  const K = Math.max(...train.y) + 1
  const points = toArray(x) as number[][]
  const n = points.length

  const extent = Math.max(...points.flat().map(Math.abs))
  const bound = 1.2 * extent
  const box = Math.ceil(extent * 1.3 * 2) / 2
  const gridX = Array.from({ length: GRID }, (_, i) => -box + ((i + 0.5) * 2 * box) / GRID)
  const grid = tensor(gridX.flatMap((gy) => gridX.map((gx) => [gx, gy])))

  const key = (...path: (string | number)[]) => keyFromPath(input.seed, 'lab-jem-run', ...path)
  const net = classifierNet(input.hidden, K, key('init'))
  const logits = (p: Params, v: Value): Value => net.apply(p, v)
  const energy = (p: Params, v: Value): Value => neg(logsumexp(logits(p, v), -1))
  const fresh = (k: Key, m: number) => uniform(k, [m, 2], { low: -bound, high: bound })
  const h = input.langevinStepSize
  const noise = Math.sqrt(2 * h)

  /** SGLD on p(x) ∝ exp(−E(x)) (or on p(x | y) ∝ exp f(x)[y]): x ← x − h ∇E(x) + √(2h) ξ, kept inside the box. */
  const langevin = (p: Params, start: Value, steps: number, k: Key, cls?: number): Value => {
    const dE = grad((v: Value) =>
      cls === undefined ? sum(energy(p, v)) : neg(sum(sliceAxis(logits(p, v), 1, cls, cls + 1))),
    )
    let v = start
    for (let t = 0; t < steps; t++) {
      const step = add(sub(v, mul(dE(v), h)), mul(normal(foldIn(k, t), v.shape), noise))
      v = clip(step, -bound, bound)
    }
    return v
  }

  const checkpoint = (p: Params, step: number, k: Key): JemCheckpoint => {
    const testLogits = logits(p, test.x)
    const predicted = toArray(testLogits) as number[][]
    const right = predicted.filter((r, i) => r.indexOf(Math.max(...r)) === testY[i]).length
    const testEnergy = toFlat(energy(p, test.x))
    const oodEnergy = toFlat(energy(p, ood))
    // −E as a score that should be higher on test points than on the far shell.
    const score = [...testEnergy, ...oodEnergy].map((e) => -e)
    const isTest = score.map((_, i) => (i < testEnergy.length ? 1 : 0))
    return {
      step,
      params: Array.from(ravel(p).flat),
      logits: toArray(logits(p, grid)) as number[][],
      samples: toArray(langevin(p, fresh(foldIn(k, 0), SAMPLES), SAMPLE_STEPS, foldIn(k, 1))) as number[][],
      conditional: Array.from(
        { length: K },
        (_, c) =>
          toArray(
            langevin(p, fresh(foldIn(k, 10 + c), Math.ceil(SAMPLES / 2)), SAMPLE_STEPS, foldIn(k, 20 + c), c),
          ) as number[][],
      ),
      accuracy: right / testY.length,
      ece: expectedCalibrationError(testY, softmax(testLogits, -1), { nBins: 10 }).estimate.value,
      oodAuroc: rocAucScore(isTest, score).estimate.value,
      testEnergy,
      oodEnergy,
    }
  }

  const optimizer = adam({ learningRate: RATE })
  type Run = { params: Params; opt: ReturnType<typeof optimizer.init>; shots: JemCheckpoint[] }
  const start = net.params
  const runs: Record<'ce' | 'jem', Run> = {
    ce: { params: start, opt: optimizer.init(start), shots: [] },
    jem: { params: start, opt: optimizer.init(start), shots: [] },
  }
  // The replay buffer of JEM's negatives, started from uniform noise.
  let buffer = toArray(fresh(key('buffer'), BUFFER)) as number[][]
  const every = Math.max(1, Math.round(input.steps / CHECKPOINTS))
  for (const name of ['ce', 'jem'] as const) runs[name].shots.push(checkpoint(start, 0, key('checkpoint', name, 0)))
  yield 0

  for (let step = 1; step <= input.steps; step++) {
    const k = key('step', step)
    // The same minibatch for both models.
    const rows = toFlat(randint(foldIn(k, 0), [BATCH], 0, n))
    const bx = take(x, rows, 0)
    const by = take(y, rows, 0)
    // JEM's negatives: a batch from the buffer, some restarted from noise, moved by Langevin under the current model.
    const slots = toFlat(randint(foldIn(k, 1), [BATCH], 0, BUFFER))
    const restart = toFlat(uniform(foldIn(k, 2), [BATCH]))
    const fromNoise = toArray(fresh(foldIn(k, 3), BATCH)) as number[][]
    const begin = tensor(
      slots.map((s, i) => ((restart[i] ?? 1) < input.reinitialise ? fromNoise[i] : buffer[s]) ?? [0, 0]),
    )
    const negatives = langevin(runs.jem.params, begin, input.langevinSteps, foldIn(k, 4))
    const moved = toArray(negatives) as number[][]
    buffer = buffer.slice()
    slots.forEach((s, i) => {
      const m = moved[i]
      if (m) buffer[s] = m
    })

    for (const name of ['ce', 'jem'] as const) {
      const run = runs[name]
      const { grad: g } = valueAndGrad((p: Params) => {
        const ce = crossEntropy(logits(p, bx), by)
        if (name === 'ce') return ce
        // Contrastive divergence: lower the energy of data, raise it at the negatives, with a penalty on its size.
        const ePos = energy(p, bx)
        const eNeg = energy(p, negatives)
        const cd = sub(mean(ePos), mean(eNeg))
        const reg = mul(add(mean(square(ePos)), mean(square(eNeg))), input.regularisation)
        return add(ce, add(cd, reg))
      })(run.params)
      const { updates, state } = optimizer.update(g, run.opt, run.params)
      run.params = applyUpdates(run.params, updates) as Params
      run.opt = state
      if (step % every === 0 || step === input.steps)
        run.shots.push(checkpoint(run.params, step, key('checkpoint', name, step)))
    }
    if (step % every === 0) yield step / input.steps
  }
  return {
    input,
    classes: K,
    box,
    gridX,
    trueLogDensity: train.logProb ? toFlat(train.logProb(grid)) : null,
    data: points,
    labels: train.y,
    crossEntropy: runs.ce.shots,
    jem: runs.jem.shots,
  }
}
