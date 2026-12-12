/**
 * The rotation study of the image-augmentation note, composed from engine calls: digit glyphs (`digitGlyphs`), a
 * multilayer perceptron (`mlp`) trained by `fit` with full-batch Adam, once on the stored images and once on images
 * rotated afresh at every step by an angle drawn uniformly from [-θ, θ] (engine `image.rotate`, bilinear, zeros
 * outside), and the accuracy of both on test glyphs rotated by fixed angles. The study also counts how often an upright
 * 6 or 9 is read as the other, the label a rotation by 180° swaps.
 */
import { generate, xy } from 'omai-engine/data'
import { digitGlyphs } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { accuracyScore } from 'omai-engine/metrics'
import { fit, mlp, ReLU, type Module } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath, uniform, type Key } from 'omai-engine/random'
import { image } from 'omai-engine/signal'
import { argmax, fromStorage, toFlat, type Value } from 'omai-engine/tensor'

export interface RotationInput {
  /** The largest training rotation θ in degrees (0 trains on the stored images only). */
  readonly maxAngle: number
  /** Training glyphs per digit. */
  readonly perClass: number
  readonly epochs: number
  readonly learningRate: number
  readonly seed: number
}

export interface RotationStudy {
  /** The test rotations in degrees. */
  readonly angles: number[]
  /** Accuracy at each test rotation of the network trained on the stored images. */
  readonly plain: number[]
  /** Accuracy at each test rotation of the network trained with rotations up to θ. */
  readonly augmented: number[]
  /** Share of upright test 6s and 9s that each network reads as the other digit. */
  readonly swapPlain: number
  readonly swapAugmented: number
  /** One training glyph (rows top to bottom) and rotated copies of it as the augmented network sees them. */
  readonly gallery: number[][][]
  /** The rotation of each gallery image in degrees (0 for the stored one). */
  readonly galleryAngles: number[]
}

export const SIDE = 16
export const TEST_ANGLES = [0, 15, 30, 45, 60, 90, 120, 150, 180]
const N_TEST = 500
const HIDDEN = 64
const GALLERY = 7

/** Rotate each row of a [n, SIDE²] batch by its own angle in degrees, about the image centre. */
export function rotateRows(x: Value, angles: readonly number[]): Value {
  const n = x.shape[0] ?? 0
  const pixels = toFlat(x)
  const out = new Float64Array(n * SIDE * SIDE)
  for (let i = 0; i < n; i++) {
    const rows = Array.from({ length: SIDE }, (_, r) =>
      Array.from(pixels.slice(i * SIDE * SIDE + r * SIDE, i * SIDE * SIDE + (r + 1) * SIDE), Number),
    )
    const angle = angles[i] ?? 0
    const turned = angle === 0 ? rows.flat() : Array.from(toFlat(image.rotate(rows, angle, { reshape: false })), Number)
    out.set(turned, i * SIDE * SIDE)
  }
  return fromStorage(out, [n, SIDE * SIDE], 'float64')
}

/** Angles drawn uniformly from [-θ, θ], one per row. */
function randomAngles(n: number, maxAngle: number, key: Key): number[] {
  if (maxAngle <= 0) return new Array<number>(n).fill(0)
  return Array.from(uniform(key, [n], { low: -maxAngle, high: maxAngle }).data, Number)
}

function predictions(model: Module, x: Value): number[] {
  return Array.from(toFlat(argmax(model.forward(x) as Value, -1)), Number)
}

export function rotationStudy(input: RotationInput, progress: (f: number) => void = () => {}): RotationStudy {
  const root = keyFromPath(0, 5500, input.seed)
  const glyphs = (n: number, part: number) =>
    generate(digitGlyphs, { knobs: { n, size: SIDE, jitter: 0.3, noise: 0.1 }, key: foldIn(root, part) }).data
  const train = glyphs(10 * input.perClass, 0)
  const test = glyphs(N_TEST, 1)
  const flatten = (v: Value) =>
    fromStorage(Float64Array.from(toFlat(v), Number), [v.shape[0] ?? 0, SIDE * SIDE], 'float64')
  const trainX = flatten(train.images)
  const testX = flatten(test.images)
  const testLabels = Array.from(toFlat(test.labels as Value), Number)
  // Each test glyph is turned by the test angle, clockwise or anticlockwise at random.
  const signs = Array.from(uniform(foldIn(root, 9), [N_TEST]).data, (u) => (u < 0.5 ? -1 : 1))
  const testSets = TEST_ANGLES.map((a) =>
    rotateRows(
      testX,
      signs.map((s) => s * a),
    ),
  )
  const sixesAndNines = testLabels.flatMap((y, i) => (y === 6 || y === 9 ? [i] : []))

  const run = (maxAngle: number, part: number) => {
    const model = mlp([SIDE * SIDE, HIDDEN, 10], { activation: () => new ReLU(), key: foldIn(root, 2) })
    fit(model, xy(trainX, train.labels as Value), {
      objective: (params, batch, scope) => {
        const x = batch.x as Value
        const turned = maxAngle > 0 ? rotateRows(x, randomAngles(x.shape[0] ?? 0, maxAngle, scope.key)) : x
        return crossEntropy(scope.apply(params, turned), batch.y as Value)
      },
      optimizer: adam({ learningRate: input.learningRate }),
      epochs: input.epochs,
      key: foldIn(root, 3 + part),
    })
    const accuracy = testSets.map((x) => accuracyScore(testLabels, predictions(model, x)).estimate.value)
    const upright = predictions(model, testSets[0] ?? testX)
    const swapped = sixesAndNines.filter((i) => upright[i] === 15 - (testLabels[i] ?? 0)).length
    return { accuracy, swap: sixesAndNines.length > 0 ? swapped / sixesAndNines.length : 0 }
  }
  const plain = run(0, 0)
  progress(0.5)
  const augmented = run(input.maxAngle, 1)
  progress(1)

  const sixAt = Array.from(toFlat(train.labels as Value), Number).indexOf(6)
  const first = Array.from(toFlat(trainX), Number).slice(
    Math.max(0, sixAt) * SIDE * SIDE,
    (Math.max(0, sixAt) + 1) * SIDE * SIDE,
  )
  const firstRow = fromStorage(Float64Array.from(first), [1, SIDE * SIDE], 'float64')
  const galleryAngles = [
    0,
    ...Array.from({ length: GALLERY }, (_, k) => randomAngles(1, input.maxAngle, foldIn(root, 50 + k))[0] ?? 0),
  ]
  const gallery = galleryAngles.map((a) => Array.from(toFlat(rotateRows(firstRow, [a])), Number))
  const toImage = (flat: number[]) => Array.from({ length: SIDE }, (_, r) => flat.slice(r * SIDE, (r + 1) * SIDE))
  return {
    angles: TEST_ANGLES,
    plain: plain.accuracy,
    augmented: augmented.accuracy,
    swapPlain: plain.swap,
    swapAugmented: augmented.swap,
    gallery: gallery.map(toImage),
    galleryAngles,
  }
}
