/**
 * The augmentation study of the augmentation-principles note, composed from engine calls. Two concentric circles
 * (`circles`, inner radius 0.5, noise 0.05) whose label depends on the radius alone, so every rotation about the
 * centre preserves it and a change of radius may not. A multilayer perceptron (`mlp`, trained by `fit` with
 * full-batch Adam) learns from the points on one arc of the circles, with each training point transformed afresh at
 * every step by one of three families: rotations, isotropic jitter or radial scaling. The test set covers the whole
 * circles. The label-change rate of each family is measured against the generator's exact posterior
 * (`truth.posterior`), the Bayes label of each transformed copy compared with the label it is trained on.
 */
import { generate, xy } from 'omai-engine/data'
import { circles } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { accuracyScore } from 'omai-engine/metrics'
import { fit, mlp, Tanh, type Module } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, uniform, type Key } from 'omai-engine/random'
import { argmax, fromStorage, item, softmax, toFlat, type Value } from 'omai-engine/tensor'

export type Family = 'rotation' | 'jitter' | 'scaling'

export interface FamilyInput {
  readonly family: Family
  /** The strength shown on the plane: the largest angle in degrees, the jitter's standard deviation, or the largest
   * relative change of radius. */
  readonly strength: number
  /** The arc of the circles that holds training points, in degrees from the positive x axis. */
  readonly arc: number
  readonly epochs: number
  readonly learningRate: number
  readonly seed: number
}

export interface FamilyStudy {
  /** Training points and their classes (0 outer, 1 inner). */
  readonly train: { readonly x: number[]; readonly y: number[]; readonly label: number[] }
  /** Augmented copies of the training points at the chosen strength, with the label they carry and whether the
   * Bayes label of the copy differs from it. */
  readonly copies: { readonly x: number[]; readonly y: number[]; readonly label: number[]; readonly changed: boolean[] }
  /** P(inner | x) of the augmented model and of the truth on a grid, rows bottom to top. */
  readonly grid: { readonly axis: number[]; readonly model: number[][]; readonly truth: number[][] }
  /** Test accuracy and label-change rate at each strength of the family's ladder. */
  readonly sweep: {
    readonly strengths: number[]
    readonly accuracy: number[]
    readonly changeRate: number[]
    /** Accuracy of the network trained on the stored points on augmented test points, minus its clean accuracy. */
    readonly affinity: number[]
    /** Final cross-entropy of the augmented network on augmented copies of its training points. */
    readonly diversity: number[]
  }
  /** At the chosen strength. */
  readonly accuracy: number
  readonly changeRate: number
  readonly affinity: number
  readonly diversity: number
  /** Test accuracy of the network trained on the stored points only. */
  readonly plainAccuracy: number
  /** Test accuracy of the Bayes classifier. */
  readonly bayesAccuracy: number
}

/** The strengths each family is swept over. */
export const LADDERS: Record<Family, number[]> = {
  rotation: [0, 30, 60, 90, 135, 180],
  jitter: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
  scaling: [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95],
}

export const FACTOR = 0.5
export const NOISE = 0.05
export const VIEW: [number, number] = [-1.4, 1.4]
const N_POOL = 240
const N_TEST = 400
const HIDDEN = 16
const COPIES = 4
const RATE_COPIES = 20
const GRID = 41

/**
 * Transform each row of an [n, 2] batch by one draw of the family at the given strength. Stands in for a point-data
 * augmentation modifier the engine lacks (its augmentations act on images only); see OMAI_ENGINE_GAPS.md,
 * augmentation-principles-1.
 */
export function augmentPoints(x: Value, family: Family, strength: number, key: Key): Value {
  const n = x.shape[0] ?? 0
  if (strength <= 0 || n === 0) return x
  const src = toFlat(x)
  const out = new Float64Array(2 * n)
  if (family === 'jitter') {
    const e = normal(key, [n, 2]).data
    for (let i = 0; i < 2 * n; i++) out[i] = (src[i] ?? 0) + strength * (e[i] ?? 0)
  } else if (family === 'rotation') {
    const limit = (strength * Math.PI) / 180
    const a = uniform(key, [n], { low: -limit, high: limit }).data
    for (let i = 0; i < n; i++) {
      const c = Math.cos(a[i] ?? 0)
      const s = Math.sin(a[i] ?? 0)
      const u = src[2 * i] ?? 0
      const v = src[2 * i + 1] ?? 0
      out[2 * i] = c * u - s * v
      out[2 * i + 1] = s * u + c * v
    }
  } else {
    const f = uniform(key, [n], { low: 1 - strength, high: 1 + strength }).data
    for (let i = 0; i < 2 * n; i++) out[i] = (src[i] ?? 0) * (f[Math.floor(i / 2)] ?? 1)
  }
  return fromStorage(out, [n, 2], 'float64')
}

const classes = (logits: Value): number[] => Array.from(toFlat(argmax(logits, -1)), Number)

/** The share of rows of x whose Bayes class differs from the given label. */
function changeRateOf(posterior: (x: Value) => Value, x: Value, labels: readonly number[]): number {
  const bayes = classes(posterior(x))
  return bayes.filter((b, i) => b !== labels[i]).length / Math.max(1, bayes.length)
}

/** Replicate the rows of an [n, 2] batch and its labels `copies` times. */
function replicate(x: Value, labels: readonly number[], copies: number): { x: Value; labels: number[] } {
  const src = toFlat(x)
  const n = labels.length
  const out = new Float64Array(2 * n * copies)
  for (let c = 0; c < copies; c++) for (let j = 0; j < 2 * n; j++) out[2 * n * c + j] = src[j] ?? 0
  return {
    x: fromStorage(out, [n * copies, 2], 'float64'),
    labels: Array.from({ length: copies }, () => labels).flat(),
  }
}

export function familyStudy(input: FamilyInput, progress: (f: number) => void = () => {}): FamilyStudy {
  const root = keyFromPath(0, 7310, input.seed)
  const pool = generate(circles, { knobs: { n: N_POOL, noise: NOISE, factor: FACTOR }, key: foldIn(root, 0) })
  const test = generate(circles, { knobs: { n: N_TEST, noise: NOISE, factor: FACTOR }, key: foldIn(root, 1) })
  const posterior = test.truth.posterior
  if (posterior === undefined) throw new Error('circles: no posterior in the truth')

  // Training points: those of the pool on the arc [0, arc] degrees.
  const px = toFlat(pool.data.x)
  const py = Array.from(toFlat(pool.data.y as Value), Number)
  const keep: number[] = []
  for (let i = 0; i < py.length; i++) {
    let deg = (Math.atan2(px[2 * i + 1] ?? 0, px[2 * i] ?? 0) * 180) / Math.PI
    if (deg < 0) deg += 360
    if (deg <= input.arc) keep.push(i)
  }
  const trainRows = keep.flatMap((i) => [px[2 * i] ?? 0, px[2 * i + 1] ?? 0])
  const trainLabels = keep.map((i) => py[i] ?? 0)
  const trainX = fromStorage(Float64Array.from(trainRows), [keep.length, 2], 'float64')
  const trainY = fromStorage(Int32Array.from(trainLabels), [keep.length], 'int32')
  const testLabels = Array.from(toFlat(test.data.y as Value), Number)
  const accuracyOf = (model: Module) =>
    accuracyScore(testLabels, classes(model.forward(test.data.x) as Value)).estimate.value

  const train = (strength: number, part: number): Module => {
    const model = mlp([2, HIDDEN, HIDDEN, 2], { activation: () => new Tanh(), key: foldIn(root, 2) })
    fit(model, xy(trainX, trainY), {
      objective: (params, batch, scope) =>
        crossEntropy(
          scope.apply(params, augmentPoints(batch.x as Value, input.family, strength, scope.key)),
          batch.y as Value,
        ),
      optimizer: adam({ learningRate: input.learningRate }),
      epochs: input.epochs,
      key: foldIn(root, 3 + part),
    })
    return model
  }

  const ladder = LADDERS[input.family]
  const strengths = ladder.includes(input.strength) ? ladder : [...ladder, input.strength].sort((a, b) => a - b)
  const many = replicate(trainX, trainLabels, RATE_COPIES)
  const manyY = fromStorage(Int32Array.from(many.labels), [many.labels.length], 'int32')
  const accuracy: number[] = []
  const changeRate: number[] = []
  const affinity: number[] = []
  const diversity: number[] = []
  let plain: Module | undefined
  let chosen: Module | undefined
  strengths.forEach((s, k) => {
    const model = train(s, 10 + k)
    if (s === 0) plain = model
    const copies = augmentPoints(many.x, input.family, s, foldIn(root, 100 + k))
    accuracy.push(accuracyOf(model))
    changeRate.push(changeRateOf(posterior, copies, many.labels))
    // Affinity: accuracy of the network trained on the stored points, on augmented minus clean test points.
    const reference = plain ?? model
    const shifted = augmentPoints(test.data.x, input.family, s, foldIn(root, 300 + k))
    affinity.push(
      accuracyScore(testLabels, classes(reference.forward(shifted) as Value)).estimate.value - accuracyOf(reference),
    )
    // Diversity: the final training loss of the augmented network on augmented copies of its training points.
    diversity.push(item(crossEntropy(model.forward(copies) as Value, manyY)))
    if (s === input.strength) chosen = model
    progress((k + 1) / strengths.length)
  })
  const at = strengths.indexOf(input.strength)
  const plainAccuracy = accuracy[strengths.indexOf(0)] ?? NaN

  const shown = replicate(trainX, trainLabels, COPIES)
  const copyX = augmentPoints(shown.x, input.family, input.strength, foldIn(root, 200))
  const copyFlat = toFlat(copyX)
  const copyBayes = classes(posterior(copyX))

  const axis = Array.from({ length: GRID }, (_, j) => VIEW[0] + ((VIEW[1] - VIEW[0]) * j) / (GRID - 1))
  const gridX = fromStorage(
    Float64Array.from(axis.flatMap((gy) => axis.flatMap((gx) => [gx, gy]))),
    [GRID * GRID, 2],
    'float64',
  )
  const inner = (p: Value) => {
    const flat = toFlat(p)
    return axis.map((_, i) => axis.map((__, j) => flat[2 * (i * GRID + j) + 1] ?? 0))
  }
  const model = chosen ?? train(input.strength, 99)

  return {
    train: { x: keep.map((i) => px[2 * i] ?? 0), y: keep.map((i) => px[2 * i + 1] ?? 0), label: trainLabels },
    copies: {
      x: shown.labels.map((_, i) => copyFlat[2 * i] ?? 0),
      y: shown.labels.map((_, i) => copyFlat[2 * i + 1] ?? 0),
      label: shown.labels,
      changed: copyBayes.map((b, i) => b !== shown.labels[i]),
    },
    grid: { axis, model: inner(softmax(model.forward(gridX) as Value, -1)), truth: inner(posterior(gridX)) },
    sweep: { strengths, accuracy, changeRate, affinity, diversity },
    accuracy: accuracy[at] ?? NaN,
    changeRate: changeRate[at] ?? NaN,
    affinity: affinity[at] ?? NaN,
    diversity: diversity[at] ?? NaN,
    plainAccuracy,
    bayesAccuracy: accuracyScore(testLabels, classes(posterior(test.data.x))).estimate.value,
  }
}
