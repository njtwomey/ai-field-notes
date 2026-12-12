/**
 * The augmentation study of the data-augmentation note, composed from engine calls: centred digit glyphs
 * (`digitGlyphs` with no jitter), a multilayer perceptron (`mlp`) trained by `fit` with full-batch Adam, once on the
 * stored images and once on images shifted afresh at every step by random crops of the zero-padded image
 * (`withRandomCrop`, the CIFAR recipe), and the test accuracy of both on test glyphs shifted by up to 0 to 4 pixels.
 */
import { asGenerated, generate, images, withRandomCrop, xy } from 'omai-engine/data'
import { digitGlyphs } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { accuracyScore } from 'omai-engine/metrics'
import { fit, mlp, ReLU, type Module } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath, type Key } from 'omai-engine/random'
import { argmax, reshape, take, tensor, toFlat, type Value } from 'omai-engine/tensor'

export interface AugmentationInput {
  /** The largest shift of the training augmentation in pixels (0 trains on the stored images only). */
  readonly padding: number
  /** Training glyphs per digit. */
  readonly perClass: number
  readonly epochs: number
  readonly learningRate: number
  readonly seed: number
}

export interface AugmentationStudy {
  /** The test shifts, in pixels. */
  readonly shifts: number[]
  readonly plain: number[]
  readonly augmented: number[]
  /** One training glyph (rows top to bottom) and augmented copies of it. */
  readonly gallery: number[][][]
  readonly galleryLabel: number
}

export const SIDE = 16
export const TEST_SHIFTS = [0, 1, 2, 3, 4]
const N_TEST = 1000
const HIDDEN = 64
const GALLERY = 7

const flatten = (imgs: Value) => reshape(imgs, [imgs.shape[0] ?? 0, SIDE * SIDE])

/** Shift each row of a [n, SIDE²] batch by a random crop of the zero-padded image (up to `padding` pixels). */
function shifted(x: Value, padding: number, key: Key): Value {
  if (padding <= 0) return x
  const batch = asGenerated(images(reshape(x, [x.shape[0] ?? 0, SIDE, SIDE, 1])))
  return flatten(withRandomCrop(batch, { padding, key }).data.images)
}

/** The engine's accuracy of the network's arg-max class on a batch. */
function accuracy(model: Module, x: Value, labels: number[]): number {
  const predicted = Array.from(toFlat(argmax(model.forward(x) as Value, -1)), Number)
  return accuracyScore(labels, predicted).estimate.value
}

export function augmentationStudy(
  input: AugmentationInput,
  progress: (f: number) => void = () => {},
): AugmentationStudy {
  const root = keyFromPath(0, 5400, input.seed)
  const glyphs = (n: number, part: number) =>
    generate(digitGlyphs, { knobs: { n, size: SIDE, jitter: 0, noise: 0.1 }, key: foldIn(root, part) }).data
  const train = glyphs(10 * input.perClass, 0)
  const test = glyphs(N_TEST, 1)
  const trainX = flatten(train.images)
  const testX = flatten(test.images)
  const testLabels = Array.from(toFlat(test.labels as Value), Number)
  const testSets = TEST_SHIFTS.map((s) => shifted(testX, s, foldIn(root, 10 + s)))

  const run = (padding: number, part: number) => {
    const model = mlp([SIDE * SIDE, HIDDEN, 10], { activation: () => new ReLU(), key: foldIn(root, 2) })
    fit(model, xy(trainX, train.labels as Value), {
      objective: (params, batch, scope) =>
        crossEntropy(scope.apply(params, shifted(batch.x as Value, padding, scope.key)), batch.y as Value),
      optimizer: adam({ learningRate: input.learningRate }),
      epochs: input.epochs,
      key: foldIn(root, 3 + part),
    })
    return testSets.map((x) => accuracy(model, x, testLabels))
  }
  const plain = run(0, 0)
  progress(0.5)
  const augmented = run(input.padding, 1)
  progress(1)

  const firstRow = take(trainX, tensor([0]), 0)
  const first = Array.from(toFlat(firstRow), Number)
  const copies = Array.from({ length: GALLERY }, (_, k) =>
    Array.from(toFlat(shifted(firstRow, input.padding, foldIn(root, 50 + k))), Number),
  )
  const toImage = (flat: number[]) => Array.from({ length: SIDE }, (_, r) => flat.slice(r * SIDE, (r + 1) * SIDE))
  return {
    shifts: TEST_SHIFTS,
    plain,
    augmented,
    gallery: [first, ...copies].map(toImage),
    galleryLabel: Number(toFlat(train.labels as Value)[0]),
  }
}
