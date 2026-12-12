/**
 * Similarity indices and the two-network study of the representation-similarity-measures figure, composed from
 * omai-engine calls.
 *
 * - Linear and RBF centred kernel alignment come from `learn.cka`; the mean canonical correlation, SVCCA (99% of the
 *   variance) and the orthogonal Procrustes similarity from `learn.meanCca`, `learn.svcca` and
 *   `learn.procrustesSimilarity`.
 * - `twoNetworks` trains two tanh MLPs on the same two-moons points with nn `fit` and returns every layer's
 *   activations, with the matrix of each index between the layers of the two networks.
 */
import { generate, xy } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { cka, meanCca, procrustesSimilarity, svcca } from 'omai-engine/learn'
import { crossEntropy } from 'omai-engine/losses'
import { fit, mlp, type Params, Tanh } from 'omai-engine/nn'
import { haarOrthogonal } from 'omai-engine/numerics/linalg'
import { adam } from 'omai-engine/optim'
import { keyFromPath, normal } from 'omai-engine/random'
import { argmax, matmul, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** The similarity indices the figure compares. */
export type Measure = 'linearCka' | 'rbfCka' | 'meanCca' | 'svcca' | 'procrustes'
export const MEASURES: readonly { readonly value: Measure; readonly label: string }[] = [
  { value: 'linearCka', label: 'linear CKA' },
  { value: 'rbfCka', label: 'RBF CKA' },
  { value: 'meanCca', label: 'mean CCA' },
  { value: 'svcca', label: 'SVCCA' },
  { value: 'procrustes', label: 'Procrustes' },
]

/** Transformations applied to one representation before comparing it. */
export type Transform = 'none' | 'rotate' | 'scale' | 'stretch' | 'linear' | 'shift'

/** Whether some unit of a representation varies across the examples. */
const hasVariance = (x: readonly number[][]): boolean => x.some((r) => r.some((v, j) => v !== x[0]?.[j]))

/** One similarity index between two representations of the same examples. */
export function similarity(measure: Measure, x: readonly number[][], y: readonly number[][]): number {
  switch (measure) {
    case 'linearCka':
      return cka(x as number[][], y as number[][])
    case 'rbfCka':
      return cka(x as number[][], y as number[][], { kernel: 'rbf' })
    case 'meanCca':
      return meanCca(x as number[][], y as number[][])
    case 'svcca':
      return svcca(x as number[][], y as number[][])
    case 'procrustes':
      // The engine refuses a representation with no variance; nothing about it can be matched, so it scores 0.
      return hasVariance(x) && hasVariance(y) ? procrustesSimilarity(x as number[][], y as number[][]) : 0
  }
}

/**
 * A transformed copy of a representation: a random rotation (Haar), an isotropic scaling by 3, a stretch of the first
 * unit by 8, a random Gaussian (invertible) linear map, or a shift of every unit by 5.
 */
export function transform(y: readonly number[][], kind: Transform, seed: number): number[][] {
  const d = y[0].length
  const times = (m: Value) => toArray(matmul(tensor(y as number[][]), m)) as number[][]
  switch (kind) {
    case 'none':
      return y.map((r) => [...r])
    case 'rotate':
      return times(haarOrthogonal(keyFromPath(seed, 9), d))
    case 'scale':
      return y.map((r) => r.map((v) => 3 * v))
    case 'stretch':
      return y.map((r) => r.map((v, j) => (j === 0 ? 8 * v : v)))
    case 'linear':
      return times(normal(keyFromPath(seed, 10), [d, d]))
    case 'shift':
      return y.map((r) => r.map((v) => v + 5))
  }
}

/** The layers compared: the input, the four tanh layers and the logits. */
export const LAYERS = ['input', 'tanh 1', 'tanh 2', 'tanh 3', 'tanh 4', 'logits']
const WIDTHS = [2, 16, 16, 16, 16, 2]
const POINTS = 240

/** The input of {@link twoNetworks}. */
export interface SimilarityInput {
  /** The second network: the same architecture from another initialisation, or untrained. */
  readonly second: 'trained' | 'untrained'
  readonly epochs: number
  readonly seed: number
}

export interface SimilarityResult {
  readonly input: SimilarityInput
  /** Activations of each layer of network A and network B, `[layer][example][unit]`. */
  readonly a: number[][][]
  readonly b: number[][][]
  /** Each index between layer i of A (rows) and layer j of B (columns). */
  readonly matrices: Record<Measure, number[][]>
  /** Training accuracy of A and B. */
  readonly accuracy: [number, number]
}

/** Train one network (or leave it at initialisation) and return its layers' activations and its accuracy. */
function network(x: number[][], y: number[], seed: number, index: number, epochs: number) {
  const model = mlp(WIDTHS, { activation: () => new Tanh(), key: keyFromPath(seed, 7, index) })
  let params: Params = model.params
  if (epochs > 0)
    params = fit(model, xy(x, y), {
      loss: (p, t) => crossEntropy(p, t),
      optimizer: adam({ learningRate: 0.01 }),
      epochs,
      key: keyFromPath(seed, 8, index),
    }).params
  const reps: number[][][] = [x.map((r) => [...r])]
  let h: Value = tensor(x)
  model.layers.forEach((layer, i) => {
    h = layer.apply((params[String(i)] ?? {}) as Params, h)
    if (layer.kind !== 'Linear' || i === model.layers.length - 1) reps.push(toArray(h) as number[][])
  })
  const predicted = toFlat(argmax(h, -1))
  const accuracy = y.reduce((a, v, i) => a + (predicted[i] === v ? 1 : 0), 0) / y.length
  return { reps, accuracy }
}

/** Train two networks and compare every pair of their layers under every index (a few seconds). */
export function twoNetworks(input: SimilarityInput, progress: (fraction: number) => void = () => {}): SimilarityResult {
  const data = generate(moons, { knobs: { n: POINTS, noise: 0.15 }, key: keyFromPath(1, 0) }).data
  const x = toArray(data.x) as number[][]
  const y = Array.from(toFlat(data.y))
  const netA = network(x, y, input.seed, 0, input.epochs)
  progress(0.25)
  const netB = network(x, y, input.seed, 1, input.second === 'trained' ? input.epochs : 0)
  progress(0.5)
  const matrices = {} as Record<Measure, number[][]>
  MEASURES.forEach(({ value }, m) => {
    matrices[value] = netA.reps.map((ra) => netB.reps.map((rb) => similarity(value, ra, rb)))
    progress(0.5 + (0.5 * (m + 1)) / MEASURES.length)
  })
  return { input, a: netA.reps, b: netB.reps, matrices, accuracy: [netA.accuracy, netB.accuracy] }
}
