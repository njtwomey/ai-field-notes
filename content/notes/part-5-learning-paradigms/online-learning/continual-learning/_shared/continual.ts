/**
 * Continual learning on split digits, composed from engine calls. It stands in for the engine's missing `continualRun`
 * and `diagonalFisher` (OMAI_ENGINE_GAPS.md, continual-learning-1) and serves the figures of
 * `regularisation-based-continual-learning`, `replay-and-architectural-methods` and
 * `continual-learning-with-pretrained-models` (through `continual-runs.stage.ts`).
 *
 * The data are the engine's 8 by 8 handwritten digits (`digits`, grey levels scaled to [0, 1]). Each class is split
 * 70/30 into training and test rows by a seeded permutation, and the ten classes form five tasks of two digits each,
 * {0, 1}, {2, 3}, ..., {8, 9}, as in split MNIST.
 *
 * The network is the engine `mlp` [64, hidden, 10] with tanh units, trained by the engine `fit` with Adam on the
 * cross-entropy (engine `crossEntropy`), minibatches of 32, for a number of epochs per task. Three scenarios:
 * - `task`: task-incremental split digits; the loss and the prediction use only the two output units of the example's
 *   task;
 * - `class`: class-incremental split digits; the loss and the prediction use all ten output units;
 * - `domain`: domain-incremental permuted digits ({@link permutedDigits}); all ten units.
 *
 * Methods:
 * - `finetune`: train on each task in turn, nothing else;
 * - `ewc`: online elastic weight consolidation; after each task the diagonal Fisher of the task's model, estimated with
 *   labels sampled from the model on up to 200 training rows, is added to the running sum F, the anchor θ* is reset
 *   to the current weights, and later tasks pay (λ/2) Σ F_i (θ_i − θ*_i)² (fit's `penalty`);
 * - `replay`: experience replay; a memory keeps `memory` random training rows of every class seen, and each step adds
 *   the cross-entropy on the whole memory to the minibatch's;
 * - `joint`: train on the union of all tasks seen so far (the upper reference).
 */
import { grad } from 'omai-engine/autodiff'
import { xy } from 'omai-engine/data'
import { digits } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { pca } from 'omai-engine/decomposition'
import { pairwiseDistances } from 'omai-engine/distances'
import { nearestCentroid } from 'omai-engine/learn'
import { fit, Linear, mlp, type Module, type Params, Tanh } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { categorical, keyFromPath, permutation } from 'omai-engine/random'
import {
  add,
  logSoftmax,
  mul,
  softmax,
  square,
  sub,
  sum,
  takeAlongAxis,
  tanh,
  tensor,
  toArray,
  toFlat,
  treeLeaves,
  treeMap,
  type Value,
} from 'omai-engine/tensor'

/** Tasks in the split-digits stream. */
export const TASKS = 5
/** Classes per task. */
export const PER_TASK = 2
const CLASSES = TASKS * PER_TASK
const FISHER_ROWS = 200

export type Scenario = 'task' | 'domain' | 'class'
export type Method = 'finetune' | 'ewc' | 'replay' | 'joint'

/** One task's rows: inputs in [0, 1]^64 and digit labels 0 to 9. */
export interface Task {
  readonly classes: number[]
  readonly xTrain: number[][]
  readonly yTrain: number[]
  readonly xTest: number[][]
  readonly yTest: number[]
}

/** The digits with grey levels in [0, 1], and their labels. */
function digitRows(): { x: number[][]; y: number[] } {
  const d = digits()
  return { x: (toArray(d.x) as number[][]).map((r) => r.map((v) => v / 16)), y: Array.from(toFlat(d.y)) }
}

/**
 * The five tasks of split digits, each class split 70/30 into training and test rows by a seeded permutation. With
 * `reserve` > 0 that share of each class's rows is set aside first (for a pretraining pool, {@link reservedRows}) and
 * the rest is split 70/30.
 */
export function splitDigits(seed: number, reserve = 0): Task[] {
  const { x, y } = digitRows()
  return Array.from({ length: TASKS }, (_, t) => {
    const classes = Array.from({ length: PER_TASK }, (_, j) => PER_TASK * t + j)
    const task: Task = { classes, xTrain: [], yTrain: [], xTest: [], yTest: [] }
    for (const c of classes) {
      const rows = y.flatMap((v, i) => (v === c ? [i] : []))
      const all = Array.from(toFlat(permutation(keyFromPath(seed, 1, c), rows.length)))
      const order = all.slice(Math.round(reserve * rows.length))
      const cut = Math.round(0.7 * order.length)
      order.forEach((o, k) => {
        const i = rows[o] ?? 0
        if (k < cut) {
          task.xTrain.push(x[i] ?? [])
          task.yTrain.push(c)
        } else {
          task.xTest.push(x[i] ?? [])
          task.yTest.push(c)
        }
      })
    }
    return task
  })
}

/** The rows that `splitDigits(seed, reserve)` sets aside, with their labels. */
export function reservedRows(seed: number, reserve: number): { x: number[][]; y: number[] } {
  const { x, y } = digitRows()
  const out: { x: number[][]; y: number[] } = { x: [], y: [] }
  for (let c = 0; c < CLASSES; c++) {
    const rows = y.flatMap((v, i) => (v === c ? [i] : []))
    const all = Array.from(toFlat(permutation(keyFromPath(seed, 1, c), rows.length)))
    for (const o of all.slice(0, Math.round(reserve * rows.length))) {
      out.x.push(x[rows[o] ?? 0] ?? [])
      out.y.push(c)
    }
  }
  return out
}

/**
 * The five tasks of permuted digits (domain-incremental): every task has all ten classes, with the 64 pixels shuffled
 * by a fixed seeded permutation of its own (the identity for the first task). Each task takes `perTask` training rows
 * and the test rows of a 70/30 split.
 */
export function permutedDigits(seed: number, perTask = 500): Task[] {
  const { x, y } = digitRows()
  const order = Array.from(toFlat(permutation(keyFromPath(seed, 1), y.length)))
  const cut = Math.round(0.7 * y.length)
  return Array.from({ length: TASKS }, (_, t) => {
    const pixels =
      t === 0 ? Array.from({ length: 64 }, (_, i) => i) : Array.from(toFlat(permutation(keyFromPath(seed, 6, t), 64)))
    const shuffle = (r: number[]) => pixels.map((p) => r[p] ?? 0)
    const train = order.slice(0, cut)
    const start = (t * perTask) % Math.max(1, train.length - perTask)
    const rows = train.slice(start, start + perTask)
    const test = order.slice(cut)
    return {
      classes: Array.from({ length: CLASSES }, (_, c) => c),
      xTrain: rows.map((i) => shuffle(x[i] ?? [])),
      yTrain: rows.map((i) => y[i] ?? 0),
      xTest: test.map((i) => shuffle(x[i] ?? [])),
      yTest: test.map((i) => y[i] ?? 0),
    }
  })
}

/** The stream of a scenario: permuted digits for domain-incremental learning, split digits otherwise. */
export function streamOf(scenario: Scenario, seed: number): Task[] {
  return scenario === 'domain' ? permutedDigits(seed) : splitDigits(seed)
}

/** Logits restricted to the scenario: the two units of each row's task (task-incremental), or all ten. */
function scoped(logits: Value, labels: readonly number[], scenario: Scenario): { logits: Value; target: Value } {
  if (scenario !== 'task') return { logits, target: tensor(labels, { dtype: 'int32' }) }
  const first = labels.map((c) => c - (c % PER_TASK))
  const columns = tensor(
    first.map((f) => Array.from({ length: PER_TASK }, (_, j) => f + j)),
    { dtype: 'int32' },
  )
  return {
    logits: takeAlongAxis(logits, columns, 1),
    target: tensor(
      labels.map((c) => c % PER_TASK),
      { dtype: 'int32' },
    ),
  }
}

/** Mean cross-entropy of a network's logits on labelled rows, in the scenario. */
function loss(logits: Value, labels: readonly number[], scenario: Scenario): Value {
  const s = scoped(logits, labels, scenario)
  return crossEntropy(s.logits, s.target)
}

/** Accuracy on labelled rows: the arg-max over the task's units (task-incremental) or over all units. */
export function accuracy(logits: number[][], labels: readonly number[], scenario: Scenario): number {
  let right = 0
  logits.forEach((row, i) => {
    const c = labels[i] ?? 0
    const from = scenario === 'task' ? c - (c % PER_TASK) : 0
    const to = scenario === 'task' ? from + PER_TASK : row.length
    let best = from
    for (let j = from + 1; j < to; j++) if ((row[j] ?? -Infinity) > (row[best] ?? -Infinity)) best = j
    if (best === c) right++
  })
  return labels.length === 0 ? 0 : right / labels.length
}

/**
 * The diagonal of the Fisher information of a classifier at its parameters, averaged over rows: E_x E_{y ~ p(y | x)}
 * (∂ log p(y | x) / ∂θ_i)², with one label per row sampled from the model (in the scenario's units).
 */
export function diagonalFisher(
  apply: (params: Params, x: Value) => Value,
  params: Params,
  x: readonly number[][],
  labels: readonly number[],
  scenario: Scenario,
  seed: number,
): Params {
  let total = treeMap((p) => mul(p, 0), params)
  x.forEach((row, i) => {
    const c = labels[i] ?? 0
    const logits = scoped(apply(params, tensor([row])), [c], scenario).logits
    const probs = toFlat(softmax(logits, -1))
    const drawn = toFlat(categorical(keyFromPath(seed, 7, i), Array.from(probs), [1]))[0] ?? 0
    const g = grad((p: Params) => {
      const lp = logSoftmax(scoped(apply(p, tensor([row])), [c], scenario).logits, -1)
      return sum(mul(lp, tensor([Array.from(probs, (_, j) => (j === drawn ? 1 : 0))])))
    })(params)
    total = treeMap((t, gi) => add(t, square(gi)), total, g)
  })
  return treeMap((t) => mul(t, 1 / Math.max(1, x.length)), total)
}

/** Options of {@link continualRun}. */
export interface RunOptions {
  readonly method: Method
  readonly scenario: Scenario
  /** Hidden units of the network. */
  readonly hidden: number
  readonly epochs: number
  readonly rate: number
  /** EWC strength λ. */
  readonly lambda?: number
  /** Replay memory per class. */
  readonly memory?: number
  readonly seed: number
}

/** The accuracy matrix of a run and its summaries. */
export interface RunResult {
  /** R[i][j]: accuracy on task j's test rows after training on task i. */
  readonly matrix: number[][]
  /** Mean of the last row. */
  readonly acc: number
  /** Mean of R[T][j] − R[j][j] over the first T − 1 tasks. */
  readonly bwt: number
}

/** ACC and BWT of an accuracy matrix. */
export function summarise(matrix: number[][]): { acc: number; bwt: number } {
  const T = matrix.length
  const last = matrix[T - 1] ?? []
  const acc = last.reduce((a, v) => a + v, 0) / Math.max(1, T)
  let bwt = 0
  for (let j = 0; j < T - 1; j++) bwt += (last[j] ?? 0) - (matrix[j]?.[j] ?? 0)
  return { acc, bwt: T > 1 ? bwt / (T - 1) : 0 }
}

/** Train one network on the tasks of its scenario's stream in turn by one method; returns the accuracy matrix. */
export function continualRun(o: RunOptions, tasks: Task[] = streamOf(o.scenario, o.seed)): RunResult {
  const net = mlp([64, o.hidden, CLASSES], { activation: () => new Tanh(), key: keyFromPath(o.seed, 2) })
  return continualFit(net, tasks, o)
}

/** Train a module (inputs to ten logits) on the tasks in turn by one method; returns the accuracy matrix. */
export function continualFit(net: Module, tasks: Task[], o: Omit<RunOptions, 'hidden'>): RunResult {
  const apply = (p: Params, x: Value) => net.apply(p, x)
  let fisher: Params | undefined
  let anchor: Params | undefined
  const memX: number[][] = []
  const memY: number[] = []
  const matrix: number[][] = []
  tasks.forEach((task, k) => {
    const seen = tasks.slice(0, k + 1)
    const xs = o.method === 'joint' ? seen.flatMap((t) => t.xTrain) : task.xTrain
    const ys = o.method === 'joint' ? seen.flatMap((t) => t.yTrain) : task.yTrain
    const memoryX = memX.length > 0 ? tensor(memX) : undefined
    const memoryY = [...memY]
    const F = fisher
    const A = anchor
    const lambda = o.lambda ?? 0
    fit(net, xy(xs, ys), {
      objective: (params, batch, scope) => {
        const labels = Array.from(toFlat(batch.y), Math.round)
        let l = loss(scope.apply(params, batch.x), labels, o.scenario)
        if (o.method === 'replay' && memoryX) l = add(l, loss(scope.apply(params, memoryX), memoryY, o.scenario))
        return l
      },
      ...(o.method === 'ewc' && F && A
        ? {
            penalty: (params: Params) =>
              mul(
                treeLeaves(treeMap((p, f, a) => sum(mul(f, square(sub(p, a)))), params, F, A)).reduce((s, v) =>
                  add(s, v),
                ),
                lambda / 2,
              ),
          }
        : {}),
      optimizer: adam({ learningRate: o.rate }),
      epochs: o.epochs,
      batchSize: 32,
      key: keyFromPath(o.seed, 3, k),
    })
    const params = net.params
    if (o.method === 'ewc') {
      const order = Array.from(toFlat(permutation(keyFromPath(o.seed, 4, k), task.xTrain.length))).slice(0, FISHER_ROWS)
      const f = diagonalFisher(
        apply,
        params,
        order.map((i) => task.xTrain[i] ?? []),
        order.map((i) => task.yTrain[i] ?? 0),
        o.scenario,
        1000 * o.seed + k,
      )
      fisher = fisher ? treeMap((a, b) => add(a, b), fisher, f) : f
      anchor = params
    }
    if (o.method === 'replay' && (o.memory ?? 0) > 0) {
      for (const c of task.classes) {
        const rows = task.yTrain.flatMap((v, i) => (v === c ? [i] : []))
        const order = Array.from(toFlat(permutation(keyFromPath(o.seed, 5, c), rows.length))).slice(0, o.memory)
        for (const r of order) {
          memX.push(task.xTrain[rows[r] ?? 0] ?? [])
          memY.push(c)
        }
      }
    }
    matrix.push(tasks.map((t) => accuracy(toArray(apply(params, tensor(t.xTest))) as number[][], t.yTest, o.scenario)))
  })
  return { matrix, ...summarise(matrix) }
}

// ---------------------------------------------------------------------------------------------------------------
// Continual learning on a frozen backbone

/**
 * Frozen feature maps standing in for a pretrained backbone, each fitted once before the stream starts and never
 * changed:
 * - `pixels`: the 64 grey levels themselves;
 * - `random`: a random, untrained layer of 128 tanh units (engine `mlp` at its initialisation);
 * - `pca`: the top 20 principal components (engine `pca`) of the unlabelled pretraining pool;
 * - `supervised`: the 64 tanh units of an engine `mlp` [64, 64, 10] trained by `fit` on the labelled pretraining
 *   pool, which holds all ten classes (so the backbone has seen the stream's classes, as an ImageNet backbone has seen
 *   most classes of split CIFAR).
 */
export type Backbone = 'pixels' | 'random' | 'pca' | 'supervised'
/** Ways of learning the classes on frozen features. */
export type HeadMethod = 'head' | 'replay' | 'ncm' | 'joint'
/** Share of each class kept out of the stream for pretraining. */
export const RESERVE = 0.3

/** The feature map of a backbone, fitted on the pretraining pool. */
export function backboneOf(backbone: Backbone, seed: number): (x: number[][]) => number[][] {
  if (backbone === 'pixels') return (x) => x
  const pool = reservedRows(seed, RESERVE)
  if (backbone === 'pca') {
    const fitted = pca.with({ nComponents: 20 }).fit({ x: pool.x })
    return (x) => toArray(fitted.transform(x)) as number[][]
  }
  const width = backbone === 'random' ? 128 : 64
  const net = mlp([64, width, CLASSES], { activation: () => new Tanh(), key: keyFromPath(seed, 8) })
  if (backbone === 'supervised')
    fit(net, xy(pool.x, pool.y), {
      loss: (p, t) => crossEntropy(p, tensor(Array.from(toFlat(t), Math.round), { dtype: 'int32' })),
      optimizer: adam({ learningRate: 0.01 }),
      epochs: 30,
      batchSize: 32,
      key: keyFromPath(seed, 9),
    })
  const layer = net.layers[0] as Module
  const weights = (net.params as Record<string, Params>)['0'] as Params
  return (x) => toArray(tanh(layer.apply(weights, tensor(x)))) as number[][]
}

/** Options of {@link frozenRun}. */
export interface FrozenOptions {
  readonly backbone: Backbone
  readonly method: HeadMethod
  readonly epochs: number
  readonly rate: number
  /** Replay memory per class (method `replay`). */
  readonly memory?: number
  readonly seed: number
}

/**
 * Class-incremental learning of split digits on a frozen backbone: a linear softmax head (engine `Linear`, `fit`)
 * trained on each task in turn, the same with replay, the nearest class mean (engine `nearestCentroid`, fitted per task;
 * a class's mean is computed once, from its own task, and kept), or the head trained on all tasks so far.
 */
export function frozenRun(o: FrozenOptions, features = backboneOf(o.backbone, o.seed)): RunResult {
  const tasks = splitDigits(o.seed, RESERVE).map((t) => ({
    ...t,
    xTrain: features(t.xTrain),
    xTest: features(t.xTest),
  }))
  const dim = tasks[0]?.xTrain[0]?.length ?? 0
  const matrix: number[][] = []
  if (o.method === 'ncm') {
    const centroids: number[][] = []
    const labels: number[] = []
    for (const task of tasks) {
      const fitted = nearestCentroid().fit({ x: task.xTrain, y: task.yTrain })
      centroids.push(...fitted.params.centroids)
      labels.push(...fitted.params.classes)
      matrix.push(
        tasks.map((t) => {
          const dist = toArray(pairwiseDistances(t.xTest, centroids, 'sqeuclidean')) as number[][]
          const scores = dist.map((row) => {
            const s = new Array<number>(CLASSES).fill(-Infinity)
            row.forEach((v, j) => (s[labels[j] ?? 0] = -v))
            return s
          })
          return accuracy(scores, t.yTest, 'class')
        }),
      )
    }
    return { matrix, ...summarise(matrix) }
  }
  const head = new Linear(dim, CLASSES, { key: keyFromPath(o.seed, 10) })
  return continualFit(head, tasks, { ...o, scenario: 'class', method: o.method === 'head' ? 'finetune' : o.method })
}
