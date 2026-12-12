/**
 * The pruning study of the pruning-and-sparsity note, composed from engine calls: the 8 × 8 handwritten digits
 * (`digits`, split by `trainTestSplit`), a multilayer perceptron with two hidden ReLU layers (`mlp`) trained by `fit`
 * with minibatch Adam, then pruned by four rules at a ladder of sparsities and by two N:M patterns. Each mask is
 * scored as it is (one-shot) and after a short fine-tune of the surviving weights under the mask (`fit` on
 * `applyMasks`). The masks come from the engine's pruning functions: `globalMagnitudeMasks` (one magnitude threshold
 * over every weight), `magnitudeMask` per layer, `structuredMask` (whole hidden units, by the L2 norm of their incoming
 * weights), `magnitudeMask` of uniform noise (random pruning) and `nmMask`. Structured pruning also removes each pruned
 * unit's bias and outgoing weights; the engine's `structuredMask` acts on one tensor, so that bookkeeping across layers
 * is done here (`pruneMasks`, `structuredUnits`) and stands in for a missing engine function (OMAI_ENGINE_GAPS.md,
 * inference-1).
 */
import { trainTestSplit, xyClasses } from 'omai-engine/data'
import { digits } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { accuracyScore } from 'omai-engine/metrics'
import {
  applyMasks,
  fit,
  globalMagnitudeMasks,
  magnitudeMask,
  mlp,
  nmMask,
  ReLU,
  sparsityOf,
  structuredMask,
  type Masks,
  type Params,
} from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath, uniform } from 'omai-engine/random'
import { argmax, fromStorage, mul, toFlat, type Tensor, type Value } from 'omai-engine/tensor'

/** How the zeros are chosen. */
export type PruneMethod = 'global' | 'layerwise' | 'structured' | 'random'

export const METHOD_LABELS: Record<PruneMethod, string> = {
  global: 'magnitude, one global threshold',
  layerwise: 'magnitude, same fraction per layer',
  structured: 'structured: whole hidden units',
  random: 'random, same fraction per layer',
}

export const METHODS = Object.keys(METHOD_LABELS) as PruneMethod[]

/** N:M patterns: keep n of every m consecutive weights of a row. */
export const NM_PATTERNS = [
  { name: '2:4', n: 2, m: 4 },
  { name: '1:4', n: 1, m: 4 },
] as const

/** Target sparsities scored without fine-tuning. */
export const ONE_SHOT_LEVELS = [...Array.from({ length: 20 }, (_, i) => i / 20), 0.98]

/** Target sparsities also scored after fine-tuning. */
export const FINE_TUNE_LEVELS = [0.5, 0.7, 0.8, 0.9]

/** One linear layer's weights, row-major `[out, in]` as the engine stores them, and its bias. */
export interface LayerWeights {
  readonly rows: number
  readonly cols: number
  readonly weight: number[]
  readonly bias: number[]
}

/** 0/1 masks of one layer, with the layout of {@link LayerWeights}. */
export interface LayerMask {
  readonly weight: number[]
  readonly bias: number[]
}

const matrix = (values: readonly number[], rows: number, cols: number): Tensor =>
  fromStorage(Float64Array.from(values), [rows, cols], 'float64')
const flat = (x: Value): number[] => Array.from(toFlat(x), Number)
const ones = (n: number): number[] => new Array<number>(n).fill(1)

/** The fraction of weights (biases excluded) a set of masks removes. */
export function maskSparsity(masks: readonly LayerMask[]): number {
  return sparsityOf(masks.flatMap((m) => m.weight))
}

/**
 * Hidden units to remove from every hidden layer so that structured pruning removes the fraction of weights closest to
 * `sparsity`. Removing a unit removes its incoming row and bias and its outgoing column in the next layer.
 */
export function structuredUnits(layers: readonly LayerWeights[], sparsity: number): number {
  const width = Math.min(...layers.slice(0, -1).map((l) => l.rows))
  const total = layers.reduce((a, l) => a + l.rows * l.cols, 0)
  let best = 0
  let gap = Infinity
  for (let k = 0; k < width; k++) {
    let removed = 0
    let previous = 0
    layers.forEach((l, i) => {
      const rows = i < layers.length - 1 ? k : 0
      removed += rows * l.cols + (l.rows - rows) * previous
      previous = rows
    })
    const g = Math.abs(removed / total - sparsity)
    if (g < gap) {
      gap = g
      best = k
    }
  }
  return best
}

/**
 * The masks of one pruning rule at a target sparsity. Magnitude and random rules prune weights only; structured pruning
 * removes the hidden units with the smallest incoming L2 norm from every hidden layer (never output units), with their
 * biases and outgoing weights, at the unit count closest to the target. Random masks rank one seeded uniform draw per
 * layer, so they are nested: a higher target removes a superset of the weights.
 */
export function pruneMasks(
  layers: readonly LayerWeights[],
  method: PruneMethod,
  sparsity: number,
  seed: number,
): LayerMask[] {
  const weights = layers.map((l) => matrix(l.weight, l.rows, l.cols))
  if (method === 'global') {
    const tree: Params = Object.fromEntries(weights.map((w, i) => [String(i), w]))
    const masks = globalMagnitudeMasks(tree, sparsity) as unknown as Record<string, Value>
    return layers.map((l, i) => ({ weight: flat(masks[String(i)] as Value), bias: ones(l.rows) }))
  }
  if (method === 'layerwise') {
    return layers.map((l, i) => ({ weight: flat(magnitudeMask(weights[i] as Tensor, sparsity)), bias: ones(l.rows) }))
  }
  if (method === 'random') {
    return layers.map((l, i) => {
      const noise = uniform(keyFromPath(seed, 7101, i), [l.rows, l.cols])
      return { weight: flat(magnitudeMask(noise, sparsity)), bias: ones(l.rows) }
    })
  }
  const units = structuredUnits(layers, sparsity)
  let removedBefore: boolean[] = []
  return layers.map((l, i) => {
    const hidden = i < layers.length - 1
    const rowMask = hidden
      ? flat(structuredMask(weights[i] as Tensor, units / l.rows, { axis: 0, norm: 2 }))
      : ones(l.rows * l.cols)
    const keptRow = Array.from({ length: l.rows }, (_, r) => !hidden || rowMask[r * l.cols] === 1)
    const weight = rowMask.map((v, j) => (removedBefore[j % l.cols] ? 0 : v))
    removedBefore = keptRow.map((k) => !k)
    return { weight, bias: keptRow.map((k) => (k ? 1 : 0)) }
  })
}

/** The masks of N:M sparsity: in every group of m consecutive inputs of a row, keep the n largest in magnitude. */
export function nmMasks(layers: readonly LayerWeights[], n: number, m: number): LayerMask[] {
  return layers.map((l) => ({ weight: flat(nmMask(matrix(l.weight, l.rows, l.cols), n, m)), bias: ones(l.rows) }))
}

export interface PruningInput {
  /** Units in each of the two hidden layers (a multiple of 4, for the N:M patterns). */
  readonly width: number
  /** Epochs of dense training. */
  readonly epochs: number
  /** Epochs of fine-tuning after each pruning. */
  readonly fineTuneEpochs: number
  /** Adam's step size in dense training. */
  readonly learningRate: number
  /** Adam's step size in fine-tuning, smaller so that the survivors stay near the dense solution. */
  readonly fineTuneRate: number
  readonly seed: number
}

/** Test accuracy against sparsity reached, one series per rule. */
export interface AccuracyCurve {
  readonly sparsity: number[]
  readonly accuracy: number[]
}

export interface PruningStudy {
  readonly nTrain: number
  readonly nTest: number
  readonly denseAccuracy: number
  /** The trained dense network, input side first. */
  readonly layers: LayerWeights[]
  readonly oneShot: Record<PruneMethod, AccuracyCurve>
  readonly fineTuned: Record<PruneMethod, AccuracyCurve>
  readonly nm: { name: string; sparsity: number; oneShot: number; fineTuned: number }[]
}

export const BATCH_SIZE = 64

type Tree = Record<string, Record<string, Value>>

/** Train the dense network, then prune it by every rule and score each mask before and after fine-tuning. */
export function pruningStudy(input: PruningInput, progress: (f: number) => void = () => {}): PruningStudy {
  const root = keyFromPath(input.seed, 7100)
  const data = digits()
  const { train, test } = trainTestSplit(xyClasses(mul(data.x, 1 / 16), data.y), {
    testSize: 0.4,
    key: foldIn(root, 0),
  })
  const labels = flat(test.y)
  const model = mlp([64, input.width, input.width, 10], { activation: () => new ReLU(), key: foldIn(root, 1) })
  const total = 1 + METHODS.length * FINE_TUNE_LEVELS.length + NM_PATTERNS.length
  let done = 0
  const tick = () => progress(++done / total)

  const dense = fit(model, train, {
    loss: crossEntropy,
    optimizer: adam({ learningRate: input.learningRate }),
    epochs: input.epochs,
    batchSize: BATCH_SIZE,
    key: foldIn(root, 2),
  }).params as Tree
  tick()
  const keys = Object.keys(dense).sort((a, b) => Number(a) - Number(b))
  const layers: LayerWeights[] = keys.map((k) => {
    const w = dense[k]?.['weight'] as Value
    return { rows: w.shape[0] ?? 0, cols: w.shape[1] ?? 0, weight: flat(w), bias: flat(dense[k]?.['bias'] as Value) }
  })

  const score = (params: Params): number =>
    accuracyScore(labels, flat(argmax(model.apply(params, test.x, { train: false }), -1))).estimate.value
  const toEngine = (masks: readonly LayerMask[]): Masks => {
    const tree: Tree = {}
    keys.forEach((k, i) => {
      const l = layers[i] as LayerWeights
      const m = masks[i] as LayerMask
      tree[k] = {
        weight: matrix(m.weight, l.rows, l.cols),
        bias: fromStorage(Float64Array.from(m.bias), [l.rows], 'float64'),
      }
    })
    return tree as unknown as Masks
  }
  const state: Record<string, Value> = {}
  for (const [layer, leaves] of Object.entries(dense)) {
    for (const [name, leaf] of Object.entries(leaves)) state[`${layer}.${name}`] = leaf
  }
  /** Fine-tune the surviving weights from the dense solution under a mask; returns the test accuracy. */
  const fineTune = (masks: Masks, salt: number): number => {
    model.loadStateDict(state)
    const tuned = fit(model, train, {
      objective: (p, batch, scope) =>
        crossEntropy(scope.apply(applyMasks(p, masks), batch.x as Value), batch.y as Value),
      optimizer: adam({ learningRate: input.fineTuneRate }),
      epochs: input.fineTuneEpochs,
      batchSize: BATCH_SIZE,
      key: foldIn(root, 100 + salt),
    }).params
    tick()
    return score(applyMasks(tuned, masks))
  }

  const curve = (): AccuracyCurve => ({ sparsity: [], accuracy: [] })
  const oneShot = Object.fromEntries(METHODS.map((m) => [m, curve()])) as Record<PruneMethod, AccuracyCurve>
  const fineTuned = Object.fromEntries(METHODS.map((m) => [m, curve()])) as Record<PruneMethod, AccuracyCurve>
  const denseAccuracy = score(dense)
  METHODS.forEach((method, mi) => {
    for (const s of ONE_SHOT_LEVELS) {
      const masks = pruneMasks(layers, method, s, input.seed)
      oneShot[method].sparsity.push(maskSparsity(masks))
      oneShot[method].accuracy.push(score(applyMasks(dense, toEngine(masks))))
    }
    FINE_TUNE_LEVELS.forEach((s, li) => {
      const masks = pruneMasks(layers, method, s, input.seed)
      fineTuned[method].sparsity.push(maskSparsity(masks))
      fineTuned[method].accuracy.push(
        input.fineTuneEpochs > 0 ? fineTune(toEngine(masks), 10 * mi + li) : score(applyMasks(dense, toEngine(masks))),
      )
    })
  })
  const nm = NM_PATTERNS.map((p, i) => {
    const masks = nmMasks(layers, p.n, p.m)
    const engine = toEngine(masks)
    return {
      name: p.name,
      sparsity: maskSparsity(masks),
      oneShot: score(applyMasks(dense, engine)),
      fineTuned: input.fineTuneEpochs > 0 ? fineTune(engine, 90 + i) : score(applyMasks(dense, engine)),
    }
  })
  return { nTrain: train.x.shape[0] ?? 0, nTest: test.x.shape[0] ?? 0, denseAccuracy, layers, oneShot, fineTuned, nm }
}
