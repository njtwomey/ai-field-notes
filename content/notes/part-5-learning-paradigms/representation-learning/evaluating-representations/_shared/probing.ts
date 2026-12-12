/**
 * The synthetic probing study of the probing-classifiers figure, composed from omai-engine calls. Sixty word types
 * occur eight times each. A type's hidden property is one of three classes (its index modulo 3). A token's
 * 12-dimensional vector is strength times its class's mean, plus identity times its type's own vector, plus noise times
 * fresh Gaussian noise, all drawn with `normal`. The control task (`explain.controlTask`) gives every type a random
 * class that it keeps at every occurrence. Probes of growing capacity, softmax regression on the vector and on m random
 * ReLU features of it, are scored by held-out accuracy and by the online codelength (`explain.trainProbe`,
 * `explain.onlineCodelength`).
 */
import { controlTask, onlineCodelength, trainProbe } from 'omai-engine/explain'
import { foldIn, keyFromPath, normal } from 'omai-engine/random'
import { add, matmul, relu, tensor, toArray } from 'omai-engine/tensor'
import { ONLINE_BLOCKS, splitRows } from './probes'

/** The token vector's dimension, the word types, the tokens of each type and the classes. */
export const DIM = 12
export const TYPES = 60
export const PER_TYPE = 8
export const CLASSES = 3
/** The random ReLU features added to the vector, one probe per entry (0 is the linear probe). */
export const CAPACITIES = [0, 16, 32, 64, 128, 256] as const

/** The input of {@link probingStudy}. */
export interface ProbingInput {
  /** The scale of the class means in the token vectors. */
  readonly strength: number
  /** The scale of each type's own vector. */
  readonly identity: number
  /** The standard deviation of the per-token noise. */
  readonly noise: number
  /** The ridge weight of every probe. */
  readonly alpha: number
  /** The most L-BFGS iterations of every probe. */
  readonly steps: number
  readonly seed: number
}

/** One probe capacity: held-out accuracies and online codelengths (bits per token) on the task and the control. */
export interface ProbingRow {
  readonly capacity: number
  readonly task: number
  readonly control: number
  readonly taskBits: number
  readonly controlBits: number
}

export interface ProbingResult {
  readonly input: ProbingInput
  readonly rows: ProbingRow[]
  /** The held-out accuracy of always predicting the commonest training class. */
  readonly baseline: number
  /** The uniform code, log2 of the number of classes. */
  readonly uniformBits: number
}

/** The tokens: vectors, the type of each and the property's class. */
export function probingTokens(input: ProbingInput): { z: number[][]; types: number[]; labels: number[] } {
  const root = keyFromPath(input.seed, 1)
  const means = toArray(normal(foldIn(root, 0), [CLASSES, DIM])) as number[][]
  const own = toArray(normal(foldIn(root, 1), [TYPES, DIM])) as number[][]
  const eps = toArray(normal(foldIn(root, 2), [TYPES * PER_TYPE, DIM])) as number[][]
  const z: number[][] = []
  const types: number[] = []
  const labels: number[] = []
  for (let t = 0; t < TYPES; t++)
    for (let k = 0; k < PER_TYPE; k++) {
      const c = t % CLASSES
      const e = eps[t * PER_TYPE + k]
      types.push(t)
      labels.push(c)
      z.push(own[t].map((v, j) => input.strength * means[c][j] + input.identity * v + input.noise * e[j]))
    }
  return { z, types, labels }
}

/** The vectors with m random ReLU features appended: relu(z W + b), with W and b standard normal. */
export function withRandomFeatures(z: readonly number[][], m: number, seed: number): number[][] {
  if (m === 0) return z.map((row) => [...row])
  const key = keyFromPath(seed, 3, m)
  const w = normal(foldIn(key, 0), [DIM, m])
  const b = normal(foldIn(key, 1), [m])
  const h = toArray(relu(add(matmul(tensor(z as number[][]), w), b))) as number[][]
  return z.map((row, i) => [...row, ...h[i]])
}

/** Probe the property and its control at every capacity (a few seconds). */
export function probingStudy(input: ProbingInput, progress: (fraction: number) => void = () => {}): ProbingResult {
  const { z, types, labels } = probingTokens(input)
  const control = controlTask(types, labels, keyFromPath(input.seed, 2))
  const n = z.length
  const { train, test } = splitRows(n, keyFromPath(input.seed, 4))
  const counts = Array.from({ length: CLASSES }, (_, c) => train.filter((i) => labels[i] === c).length)
  const commonest = counts.indexOf(Math.max(...counts))
  const baseline = test.filter((i) => labels[i] === commonest).length / test.length
  const options = { classes: CLASSES, alpha: input.alpha, maxIter: input.steps }
  const testLabels = test.map((i) => labels[i])
  const testControl = test.map((i) => control[i])
  const rows: ProbingRow[] = []
  CAPACITIES.forEach((m, k) => {
    const f = withRandomFeatures(z, m, input.seed)
    const key = keyFromPath(input.seed, 5, m)
    const testRows = test.map((i) => f[i])
    const task = trainProbe(f, labels, { ...options, key }, train).accuracy(testRows, testLabels)
    const ctrl = trainProbe(f, control, { ...options, key }, train).accuracy(testRows, testControl)
    const code = { ...options, key: keyFromPath(input.seed, 6), blocks: ONLINE_BLOCKS }
    const taskBits = onlineCodelength(f, labels, code).bits / n
    const controlBits = onlineCodelength(f, control, code).bits / n
    rows.push({ capacity: m, task, control: ctrl, taskBits, controlBits })
    progress((k + 1) / CAPACITIES.length)
  })
  return { input, rows, baseline, uniformBits: Math.log2(CLASSES) }
}
