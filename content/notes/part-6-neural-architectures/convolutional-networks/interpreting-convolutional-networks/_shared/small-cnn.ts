/**
 * The small convolutional network the figures of this chapter train and then interpret: two 3 × 3 convolutions with
 * ReLU, a 2 × 2 max pool between them, global average pooling and one linear layer, on 16 × 16 greyscale images of
 * shapes. It is the architecture class activation maps need (pooled maps fed straight to a linear classifier). The model
 * is omai-engine layers and the training is the engine's `fit`; this file fixes the recipe. Training runs in the
 * chapter's stage worker (small-cnn.stage.ts); the trained parameters cross back as plain arrays (`ParamData`).
 */
import { xy } from 'omai-engine/data'
import { crossEntropy } from 'omai-engine/losses'
import { AvgPool2d, type Callback, Conv2d, Flatten, fit, Linear, MaxPool2d, ReLU, Sequential } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { fromStorage, toFlat, type Value } from 'omai-engine/tensor'
import { type ShapeName, shapeTextureDataset, type TextureName } from './shape-texture.ts'

/** Image side in pixels. */
export const SIZE = 16
/** Channels of the two convolutions. */
export const C1 = 6
export const C2 = 8

/** The layers of `smallCnn` by index (the keys of its state dict start with these). */
export const LAYER = { conv1: 0, relu1: 1, pool1: 2, conv2: 3, relu2: 4, gap: 5, flatten: 6, linear: 7 } as const

/** The layers of `smallCnn`, in order, initialised from keys of `seed`. */
function cnnLayers(classes: number, seed = 0) {
  return [
    new Conv2d(1, C1, 3, { padding: 1, key: keyFromPath(seed, 'init', 0) }),
    new ReLU(),
    new MaxPool2d(2),
    new Conv2d(C1, C2, 3, { padding: 1, key: keyFromPath(seed, 'init', 3) }),
    new ReLU(),
    new AvgPool2d(SIZE / 2),
    new Flatten(),
    new Linear(C2, classes, { key: keyFromPath(seed, 'init', 7) }),
  ]
}

/** Conv(1 → 6, 3 × 3, pad 1), ReLU, max pool 2, Conv(6 → 8, 3 × 3, pad 1), ReLU, global average pool, Linear(8 → k). */
export function smallCnn(classes: number, seed = 0) {
  return new Sequential(...cnnLayers(classes, seed))
}

/**
 * The first `depth` layers of `smallCnn`: depth 4 ends at the second convolution, before its ReLU, with output
 * [n, 8, 8, 8]. Load it with the matching entries of a trained network's parameters (`loadParams` keeps the keys
 * the trunk has).
 */
export function smallCnnTrunk(depth: number) {
  return new Sequential(...cnnLayers(1).slice(0, depth))
}

/**
 * The input rows (or columns) a unit at row (or column) i of the second convolution's 8 × 8 map reads: conv1 adds one
 * pixel on each side, the pool doubles, conv2 adds one pooled cell (two pixels) on each side, so rows 2i − 3 to 2i + 4.
 */
export const conv2Field = (i: number): [number, number] => [2 * i - 3, 2 * i + 4]

export type SmallCnn = ReturnType<typeof smallCnn>

/** A state dict as plain data: each entry's shape and values (structured-cloneable). */
export type ParamData = Record<string, { shape: number[]; data: number[] }>

/** A network's state dict as plain data. */
export function paramData(net: { stateDict(): Record<string, Value> }): ParamData {
  return Object.fromEntries(
    Object.entries(net.stateDict()).map(([k, v]) => [k, { shape: [...v.shape], data: Array.from(toFlat(v)) }]),
  )
}

/** Load plain parameters into a network (entries the network does not have are skipped). */
export function loadParams<
  N extends { stateDict(): Record<string, Value>; loadStateDict(d: Record<string, Value>): N },
>(net: N, params: ParamData): N {
  const keys = new Set(Object.keys(net.stateDict()))
  const dict = Object.fromEntries(
    Object.entries(params)
      .filter(([k]) => keys.has(k))
      .map(([k, v]) => [k, fromStorage(Float64Array.from(v.data), v.shape, 'float64') as Value]),
  )
  return net.loadStateDict(dict)
}

/** The classes of the plain-shapes task (solid fill), used by the feature-visualisation and CAM figures. */
export const SHAPE_CLASSES: readonly ShapeName[] = ['disc', 'square', 'cross']

/** What a training run is given. */
export type TrainSetup = {
  shapes: readonly ShapeName[]
  textures: readonly TextureName[]
  /** Probability that a training image's texture is redrawn at random (0: texture always matches shape). */
  restyle: number
  perClass: number
  steps: number
  learningRate: number
  batchSize: number
  seed: number
}

/** The plain-shapes recipe: 40 solid shapes per class, minibatches of 30, a given number of Adam steps and rate. */
export const shapesSetup = (steps: number, learningRate: number): TrainSetup => ({
  shapes: SHAPE_CLASSES,
  textures: ['solid', 'solid', 'solid'],
  restyle: 0,
  perClass: 40,
  steps,
  learningRate,
  batchSize: 30,
  seed: 1,
})

/** The training set of a setup: `shapeTextureDataset` with matched pairing and the setup's restyle probability. */
export function trainingSet(setup: TrainSetup) {
  return shapeTextureDataset(setup.seed, {
    size: SIZE,
    perClass: setup.perClass,
    shapes: setup.shapes,
    textures: setup.textures,
    restyle: setup.restyle,
  })
}

/** The textures of the cue-conflict task: texture i is the one paired with shape i in training (horizontal stripes with
 * discs, vertical stripes with squares, checks with crosses). */
export const CUE_TEXTURES: readonly TextureName[] = ['horizontal', 'vertical', 'checker']

/** The three test sets of the cue-conflict figure (seeds 22, 21 and 23): conflicting cues, matching cues, silhouettes. */
export const cueConflictSets = () => ({
  conflict: shapeTextureDataset(22, { size: SIZE, perClass: 50, pairing: 'conflict', textures: CUE_TEXTURES }),
  matched: shapeTextureDataset(21, { size: SIZE, perClass: 30, textures: CUE_TEXTURES }),
  silhouettes: shapeTextureDataset(23, { size: SIZE, perClass: 30, textures: ['solid', 'solid', 'solid'] }),
})

/** A finished training run: the minibatch loss of every step and the trained parameters. */
export type TrainedCnn = { losses: number[]; params: ParamData }

/** Adam on softmax cross-entropy over minibatches of the setup's training set, for `steps` steps. */
export function trainSmallCnn(setup: TrainSetup, callbacks: readonly Callback[] = []): TrainedCnn {
  const net = smallCnn(setup.shapes.length, setup.seed)
  const data = trainingSet(setup)
  const n = data.shape.length
  const x = fromStorage(data.x, [n, 1, SIZE, SIZE], 'float64')
  const result = fit(net, xy(x, Array.from(data.shape)), {
    loss: (logits, target) => crossEntropy(logits, target),
    phases: [{ optimizer: adam({ learningRate: setup.learningRate }), steps: setup.steps }],
    batchSize: setup.batchSize,
    key: keyFromPath(setup.seed, 'run'),
    callbacks,
  })
  return { losses: [...result.losses], params: paramData(net) }
}

/** One image (SIZE × SIZE values) as the network's input [1, 1, SIZE, SIZE]. */
export function asInput(image: ArrayLike<number>): Value {
  return fromStorage(Float64Array.from(image), [1, 1, SIZE, SIZE], 'float64')
}

/** The index of the largest entry. */
export const argmax = (z: readonly number[]) => z.indexOf(Math.max(...z))

/** The image of example i of a dataset's images (n × SIZE × SIZE values). */
export function imageAt(x: ArrayLike<number>, i: number): Float64Array {
  return Float64Array.from(Array.prototype.slice.call(x, i * SIZE * SIZE, (i + 1) * SIZE * SIZE) as number[])
}
