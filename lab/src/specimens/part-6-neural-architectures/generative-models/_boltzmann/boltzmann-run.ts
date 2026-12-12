/**
 * The Boltzmann figures' compute, composed from omai-engine calls (figure-specific runs): an RBM trained on bars and
 * stripes by `contrastiveDivergenceAlgorithm` (CD-k or PCD-k) with its exact log-likelihood every epoch
 * (`rbmLogLikelihood`) and Gibbs samples (`rbmGibbs`); a deep belief network stacked greedily from RBMs on noisy
 * 5 × 7 digits (`digitFont`), sampled top-down and fine-tuned with `fit` from a few labels; and the capacity curve of
 * classical (`hopfieldRecallAlgorithm`) against modern (`modernHopfieldUpdate`) Hopfield networks. The two training
 * runs go to the page's worker (`boltzmann.worker.ts`); the capacity curve is time-sliced on the page.
 */
import { generate, xy } from 'omai-engine/data'
import { barsAndStripes, digitFont } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { fit, mlp, Sigmoid } from 'omai-engine/nn'
import {
  classicalMemory,
  contrastiveDivergenceAlgorithm,
  hopfieldRecallAlgorithm,
  hopfieldWeights,
  modernHopfieldUpdate,
  RBM,
  rbmGibbs,
  rbmHiddenProbabilities,
  rbmLogLikelihood,
  rbmParamsOf,
  rbmVisibleMean,
  sampleBinary,
  type CdState,
} from 'omai-engine/nn/blocks'
import type { Params } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, Generator as RandomGenerator, keyFromPath, type Key } from 'omai-engine/random'
import { argmax, full, item, reshape, tensor, toArray, toFlat, transpose, type Value, zeros } from 'omai-engine/tensor'
import { iterate, runAlgorithm } from 'omai-engine/trace'

/** Chains drawn for the sample panels, and the Gibbs steps each runs. */
const SAMPLES = 16
const SAMPLE_STEPS = 200

/** Ancestral samples: Gibbs sampling in the top RBM from random visible states, then one pass down the stack. */
function sampleStack(stack: readonly Params[], key: Key): number[] {
  const top = stack[stack.length - 1]
  if (!top) return []
  const width = (top['weight'] as Value).shape[0] ?? 1
  const start = sampleBinary(foldIn(key, 0), full([SAMPLES, width], 0.5))
  const chain = rbmGibbs(top, start, SAMPLE_STEPS, foldIn(key, 1))
  let h: Value = stack.length === 1 ? chain.visibleMean : chain.visible
  for (let l = stack.length - 2; l >= 0; l--) {
    const p = rbmVisibleMean(stack[l] as Params, h)
    h = l === 0 ? p : sampleBinary(foldIn(key, 2 + l), p)
  }
  return toFlat(h)
}

// ── RBM ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

export interface RbmInput {
  readonly kind: 'rbm'
  /** The side of the bars-and-stripes images. */
  readonly size: number
  readonly hidden: number
  readonly k: number
  readonly persistent: boolean
  readonly epochs: number
  readonly rate: number
  readonly seed: number
  readonly batch: number
}

export interface RbmCheckpoint {
  readonly epoch: number
  /** The weights [D, H], row-major. */
  readonly weights: number[]
  /** SAMPLES images of D pixels after SAMPLE_STEPS Gibbs steps from random images. */
  readonly samples: number[]
}

export interface RbmRun {
  readonly input: RbmInput
  readonly visible: number
  readonly hidden: number
  /** The exact mean log-likelihood of the patterns at each epoch (epoch 0 first). */
  readonly logLikelihood: number[]
  /** −log(number of patterns): the uniform distribution on the patterns, the best any model can do. */
  readonly bestLogLikelihood: number
  readonly checkpoints: RbmCheckpoint[]
}

/** Every bars-and-stripes pattern of the side, as rows of 0/1 pixels. */
export function barsAndStripesRows(size: number): number[][] {
  const images = generate(barsAndStripes, { knobs: { side: size, all: true } }).data.images
  const n = images.shape[0] ?? 0
  return toArray(reshape(images, [n, size * size])) as number[][]
}

export function* rbmRun(input: RbmInput): Generator<number, RbmRun> {
  const rows = barsAndStripesRows(input.size)
  const x = tensor(rows)
  const D = input.size * input.size
  const perEpoch = Math.ceil(rows.length / input.batch)
  const algorithm = contrastiveDivergenceAlgorithm(x, {
    hidden: input.hidden,
    mode: input.persistent ? 'pcd' : 'cd',
    k: input.k,
    learningRate: input.rate,
    batchSize: input.batch,
    std: 0.1,
  })
  const run: RbmRun = {
    input,
    visible: D,
    hidden: input.hidden,
    logLikelihood: [],
    bestLogLikelihood: -Math.log(new Set(rows.map((r) => r.join(''))).size),
    checkpoints: [],
  }
  const every = Math.max(1, Math.round(input.epochs / 25))
  for (const { t, state } of iterate(algorithm, { seed: input.seed, maxSteps: input.epochs * perEpoch })) {
    if (t % perEpoch !== 0) continue
    const e = t / perEpoch
    const params = rbmParamsOf(state)
    run.logLikelihood.push(item(rbmLogLikelihood(params, x)))
    if (e % every === 0 || e === input.epochs) {
      run.checkpoints.push({
        epoch: e,
        weights: toFlat(params['weight'] as Value),
        samples: sampleStack([params], keyFromPath(input.seed, 'lab-rbm-samples', e)),
      })
      yield e / input.epochs
    }
  }
  return run
}

// ── Deep belief network ──────────────────────────────────────────────────────────────────────────────────────────────

export interface DbnInput {
  readonly kind: 'dbn'
  readonly layers: readonly number[]
  readonly epochs: number
  readonly rate: number
  readonly k: number
  /** Pixel flip probability of the noisy digits, and the images per digit. */
  readonly flip: number
  readonly perClass: number
  readonly labelsPerClass: number
  readonly fineTuneEpochs: number
  readonly seed: number
}

/** One checkpoint of pretraining: the layer being trained, its epoch, the layer-1 weights [35, H1] and the samples. */
export interface DbnCheckpoint {
  readonly layer: number
  readonly epoch: number
  readonly weights: number[]
  readonly samples: number[]
}

/** The run: reconstruction error per layer by epoch (NaN at epoch 0), the checkpoints and the fine-tune curves. */
export interface DbnRun {
  readonly input: DbnInput
  readonly sizes: number[]
  readonly reconstructionError: number[][]
  readonly checkpoints: DbnCheckpoint[]
  readonly fineTune: { pretrained: number[]; random: number[]; labelled: number; test: number } | null
}

const PIXELS = 35
const BATCH = 10

/** perClass copies of each 5 × 7 digit, each pixel flipped with probability flip (keyed draws). */
export function noisyDigits(flip: number, perClass: number, seed: number): { x: number[][]; y: number[] } {
  const font = toFlat(digitFont())
  const x: number[][] = []
  const y: number[] = []
  for (let d = 0; d < 10; d++)
    for (let k = 0; k < perClass; k++) {
      const u = toFlat(new RandomGenerator(keyFromPath(seed, 'lab-dbn-digit', d, k)).uniform([PIXELS]))
      x.push(
        Array.from({ length: PIXELS }, (_, p) => {
          const v = font[d * PIXELS + p] ?? 0
          return (u[p] ?? 1) < flip ? 1 - v : v
        }),
      )
      y.push(d)
    }
  return { x, y }
}

export function* dbnRun(input: DbnInput): Generator<number, DbnRun> {
  const { layers, epochs, flip, perClass, labelsPerClass, fineTuneEpochs, seed } = input
  const data = noisyDigits(flip, perClass, seed)
  const n = data.y.length
  const su = toFlat(new RandomGenerator(keyFromPath(seed, 'lab-dbn-split')).uniform([n]))
  const shuffled = Array.from({ length: n }, (_, r) => r).sort((a, b) => (su[a] ?? 0) - (su[b] ?? 0))
  const nTest = Math.round(0.5 * n)
  const testRows = shuffled.slice(0, nTest)
  const trainRows = shuffled.slice(nTest)

  const run: DbnRun = {
    input,
    sizes: [...layers],
    reconstructionError: layers.map(() => [Number.NaN]),
    checkpoints: [],
    fineTune: null,
  }
  const trained: Params[] = []
  const every = Math.max(1, Math.round(epochs / 10))
  const checkpoint = (layer: number, epoch: number, current: Params) => {
    run.checkpoints.push({
      layer,
      epoch,
      weights: toFlat((trained[0] ?? current)['weight'] as Value),
      samples: sampleStack([...trained, current], keyFromPath(seed, 'lab-dbn-samples', layer, epoch)),
    })
  }

  let rows: Value = tensor(trainRows.map((r) => data.x[r] ?? []))
  const perEpoch = Math.ceil(trainRows.length / BATCH)
  const work = layers.length * epochs + 2 * fineTuneEpochs
  let done = 0
  for (let l = 0; l < layers.length; l++) {
    const width = l === 0 ? PIXELS : (layers[l - 1] ?? 1)
    const algorithm = contrastiveDivergenceAlgorithm(rows, {
      hidden: layers[l] ?? 1,
      k: input.k,
      learningRate: input.rate,
      batchSize: BATCH,
      std: 0.1,
    })
    let err = 0
    let last: CdState | undefined
    for (const { t, state } of iterate(algorithm, { seed: seed + 1 + l, maxSteps: epochs * perEpoch })) {
      last = state
      if (t === 0) {
        checkpoint(l, 0, rbmParamsOf(state))
        continue
      }
      // The engine reports the mean over units; the chart shows the squared error summed over a row's units.
      err += (state.reconstructionError * width) / perEpoch
      if (t % perEpoch === 0) {
        const e = t / perEpoch
        run.reconstructionError[l]?.push(err)
        err = 0
        if (e % every === 0 || e === epochs) checkpoint(l, e, rbmParamsOf(state))
        done++
        if (e % every === 0) yield done / work
      }
    }
    if (last === undefined) break
    const model = rbmParamsOf(last)
    trained.push(model)
    rows = rbmHiddenProbabilities(model, rows)
  }
  if (fineTuneEpochs <= 0) return run

  // Fine-tune: the first labelsPerClass training rows of each digit, scored on the held-out rows.
  const taken = new Array<number>(10).fill(0)
  const labelled = trainRows.filter((r) => {
    const c = data.y[r] ?? 0
    if ((taken[c] ?? 0) >= labelsPerClass) return false
    taken[c] = (taken[c] ?? 0) + 1
    return true
  })
  const xt = tensor(testRows.map((r) => data.x[r] ?? []))
  const yt = testRows.map((r) => data.y[r] ?? 0)
  const sizes = [PIXELS, ...layers]
  const H = layers[layers.length - 1] ?? 1
  const head = new RBM(H, 10, { std: 0.1, key: keyFromPath(seed, 'lab-dbn-head') }).params
  const layerParams = (stack: readonly Params[]) => {
    const p: Record<string, { weight: Value; bias: Value }> = {}
    stack.forEach((m, l) => {
      p[String(2 * l)] = { weight: transpose(m['weight'] as Value), bias: m['hbias'] as Value }
    })
    p[String(2 * stack.length)] = { weight: transpose(head['weight'] as Value), bias: zeros([10]) }
    return p
  }
  const randomStack = layers.map(
    (h, l) => new RBM(sizes[l] ?? 1, h, { std: 0.1, key: keyFromPath(seed, 'lab-dbn-random', l) }).params,
  )
  const accuracy = (logits: Value) => {
    const guess = toFlat(argmax(logits, 1))
    return guess.reduce((a, g, i) => a + (g === yt[i] ? 1 : 0), 0) / yt.length
  }
  const tune = (stack: readonly Params[]) => {
    const net = mlp(sizes.concat(10), { activation: () => new Sigmoid() })
    net.setParams(layerParams(stack))
    const result = fit(
      net,
      xy(
        labelled.map((r) => data.x[r] ?? []),
        labelled.map((r) => data.y[r] ?? 0),
      ),
      {
        loss: (logits, target) => crossEntropy(logits, target),
        optimizer: adam({ learningRate: 0.01 }),
        epochs: fineTuneEpochs,
        readouts: { accuracy: { every: 1, read: (_p, scope) => accuracy(scope.apply(xt)) } },
      },
    )
    return (result.readouts['accuracy'] ?? []).map((r) => Number(r.value))
  }
  const pretrained = tune(trained)
  done += fineTuneEpochs
  yield done / work
  const random = tune(randomStack)
  return { ...run, fineTune: { pretrained, random, labelled: labelled.length, test: nTest } }
}

// ── Hopfield capacity ────────────────────────────────────────────────────────────────────────────────────────────────

/** Options of {@link capacityCurve}. */
export interface CapacityOptions {
  readonly units: number
  readonly maxPatterns: number
  readonly trials: number
  readonly flip: number
  readonly beta: number
  readonly seed: number
}

/** The loads P and the mean final overlap with the cued pattern of each memory. */
export interface CapacityCurve {
  readonly patterns: number[]
  readonly classical: number[]
  readonly modern: number[]
}

const overlap = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let d = 0
  for (let i = 0; i < a.length; i++) d += (a[i] ?? 0) * (b[i] ?? 0)
  return d / a.length
}

/**
 * Recall quality against load: for P = 1 to `maxPatterns` random ±1 patterns of N units, the mean overlap with the cued
 * (first) pattern after classical recall run to a fixed point (random order), and after one modern update (its
 * signs), from cues with each unit flipped with probability `flip`.
 */
export function capacityCurve(options: CapacityOptions): CapacityCurve {
  const { units: N, maxPatterns, trials, flip, beta, seed } = options
  const out: CapacityCurve = { patterns: [], classical: [], modern: [] }
  for (let P = 1; P <= maxPatterns; P++) {
    let c = 0
    let m = 0
    for (let t = 0; t < trials; t++) {
      const g = new RandomGenerator(keyFromPath(seed, 'lab-capacity', P, t))
      const X = toFlat(g.uniform([P * N])).map((v) => (v < 0.5 ? -1 : 1))
      const stored = tensor(Array.from({ length: P }, (_, k) => X.slice(k * N, (k + 1) * N)))
      const target = X.slice(0, N)
      const u = toFlat(g.uniform([N]))
      const cue = target.map((v, i) => ((u[i] ?? 1) < flip ? -v : v))
      const recalled = runAlgorithm(
        hopfieldRecallAlgorithm(classicalMemory(hopfieldWeights(stored)), cue, { order: 'random' }),
        { seed: P * 1000 + t, maxSteps: 20 * N },
      ).state.state
      c += overlap(target, recalled) / trials
      m += overlap(target, toFlat(modernHopfieldUpdate(stored, cue, beta)).map(Math.sign)) / trials
    }
    out.patterns.push(P)
    out.classical.push(c)
    out.modern.push(m)
  }
  return out
}
