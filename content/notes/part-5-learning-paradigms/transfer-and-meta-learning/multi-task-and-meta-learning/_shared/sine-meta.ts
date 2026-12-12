/**
 * Few-shot sine regression (Finn et al., 2017) composed from engine calls. It serves the figures of `meta-learning`
 * (MetaSine), `model-agnostic-meta-learning`, `reptile` (MetaTrainingCurves) and
 * `comparing-few-shot-learning-methods`.
 *
 * A task is a sine wave y = A sin(x − φ) with amplitude A uniform on [0.1, 5] and phase φ uniform on [0, π], observed at
 * x uniform on [−5, 5] (engine `curve`, no noise). The model is the engine `mlp` [1, 40, 40, 1] with ReLU units, the
 * network of Finn et al. Adaptation is plain gradient descent on the mean squared error of the support points (engine
 * `sgd`, `grad`, `applyUpdates`).
 *
 * Meta-training methods, all over the same stream of tasks:
 * - `maml`: the query loss after `innerSteps` differentiable inner steps, differentiated through them (nested
 *   `grad`, so the Hessian-vector products are exact), outer Adam;
 * - `fomaml`: the query gradient at the adapted weights, applied to the initialisation, outer Adam;
 * - `reptile`: θ ← θ + ε (mean adapted weights − θ), with ε annealed linearly to zero (Nichol et al., 2018);
 * - `pretrain`: Adam on the pooled support and query points of the tasks (joint training, no inner loop).
 *
 * These stand in for the engine's missing meta-learning runs (OMAI_ENGINE_GAPS.md, multi-task-and-meta-learning-1).
 */
import { grad } from 'omai-engine/autodiff'
import { curve } from 'omai-engine/datasets'
import { mlp, type Params, ReLU } from 'omai-engine/nn'
import { adam, applyUpdates, sgd } from 'omai-engine/optim'
import { foldIn, Generator, type Key, keyFromPath } from 'omai-engine/random'
import {
  add,
  div,
  item,
  linspace,
  mean,
  mul,
  reshape,
  sin,
  square,
  sub,
  tensor,
  toArray,
  toFlat,
  treeMap,
  type Value,
} from 'omai-engine/tensor'

/** Widths of the network: one input, two hidden layers of 40 ReLU units, one output. */
export const WIDTHS = [1, 40, 40, 1] as const
/** The inner (adaptation) learning rate α of Finn et al. */
export const INNER_RATE = 0.01
/** The 101 points on [−5, 5] at which curves are drawn and errors measured. */
export const X_GRID: number[] = Array.from(toFlat(linspace(-5, 5, 101)))

export type Method = 'maml' | 'fomaml' | 'reptile' | 'pretrain'

export const METHOD_LABELS: Record<Method, string> = {
  maml: 'MAML',
  fomaml: 'first-order MAML',
  reptile: 'Reptile',
  pretrain: 'pretrained on pooled tasks',
}

/** One sine task. */
export interface SineTask {
  readonly amplitude: number
  readonly phase: number
}

/** Points of one task as plain arrays. */
export interface Points {
  readonly x: number[]
  readonly y: number[]
}

const net = mlp([...WIDTHS], { activation: () => new ReLU(), key: keyFromPath(0, 1) })

/** A fresh initialisation of the network from a seed. */
export function initialParams(seed: number): Params {
  return mlp([...WIDTHS], { activation: () => new ReLU(), key: keyFromPath(seed, 1) }).params
}

/** A column tensor [n, 1] of the values. */
export const column = (v: readonly number[]): Value => reshape(tensor([...v]), [v.length, 1])

/** Mean squared error of the network on the points. */
export const mse = (p: Params, x: Value, y: Value): Value => mean(square(sub(net.apply(p, x), y)))

/** Draw a task: A uniform on [0.1, 5], φ uniform on [0, π]. */
export function sampleTask(key: Key): SineTask {
  const r = new Generator(key)
  return { amplitude: 0.1 + 4.9 * item(r.uniform([])), phase: Math.PI * item(r.uniform([])) }
}

/** n points of a task at x uniform on [−5, 5] (engine `curve`, no noise). */
export function taskPoints(task: SineTask, key: Key, n: number): Points {
  const d = curve(key, {
    fn: (x) => mul(task.amplitude, sin(sub(x, task.phase))),
    range: [-5, 5],
    n,
    noise: 0,
  }).data
  return { x: Array.from(toFlat(d.x)), y: Array.from(toFlat(d.y)) }
}

/** The task's function on the grid. */
export const truth = (task: SineTask): number[] => X_GRID.map((x) => task.amplitude * Math.sin(x - task.phase))

/** `steps` gradient steps of size `rate` on the mean squared error of (x, y); differentiable in p. */
export function adaptParams(p: Params, x: Value, y: Value, steps: number, rate = INNER_RATE): Params {
  const opt = sgd({ learningRate: rate })
  let state = opt.init(p)
  let q = p
  for (let s = 0; s < steps; s++) {
    const g = grad((r: Params) => mse(r, x, y))(q)
    const u = opt.update(g, state, q)
    state = u.state
    q = applyUpdates(q, u.updates) as Params
  }
  return q
}

/** Predictions of the network on the grid. */
export const predictGrid = (p: Params): number[] => Array.from(toFlat(net.apply(p, column(X_GRID))))

/**
 * Adapt from p on the support points for 0, 1, …, maxSteps steps and report the curve on the grid and the mean squared
 * error against the task's function on the grid after each.
 */
export function adaptationPath(
  p: Params,
  task: SineTask,
  support: Points,
  maxSteps: number,
  rate = INNER_RATE,
): { curves: number[][]; mse: number[] } {
  const x = column(support.x)
  const y = column(support.y)
  const target = truth(task)
  const curves: number[][] = []
  const errors: number[] = []
  let q = p
  for (let s = 0; s <= maxSteps; s++) {
    const c = predictGrid(q)
    curves.push(c)
    errors.push(c.reduce((a, v, i) => a + (v - (target[i] ?? 0)) ** 2, 0) / c.length)
    if (s < maxSteps) q = adaptParams(q, x, y, 1, rate)
  }
  return { curves, mse: errors }
}

/** Options of {@link metaTrain}. */
export interface MetaOptions {
  readonly method: Method
  readonly iterations: number
  /** Tasks per meta-update. */
  readonly metaBatch: number
  /** Support (and query) points per task. */
  readonly k: number
  readonly innerSteps: number
  /** Outer Adam rate (MAML, first-order MAML, pretraining) or initial ε (Reptile). */
  readonly outerRate: number
  readonly seed: number
  /** Evaluate every this many iterations (0: never). */
  readonly evaluateEvery?: number
  /** Number of fixed held-out tasks for the evaluation. */
  readonly evaluationTasks?: number
}

/** Result of {@link metaTrain}, plain arrays except the parameters. */
export interface MetaResult {
  readonly params: Params
  /** Iterations at which the held-out loss was measured. */
  readonly at: number[]
  /** Mean grid MSE on the held-out tasks after `innerSteps` steps on k support points. */
  readonly heldOut: number[]
}

/** The held-out tasks used to score meta-training: tasks and support sets from a fixed key. */
export function heldOutTasks(count: number, k: number): { task: SineTask; support: Points }[] {
  return Array.from({ length: count }, (_, i) => {
    const key = keyFromPath(9001, i)
    return { task: sampleTask(key), support: taskPoints(sampleTask(key), foldIn(key, 1), k) }
  })
}

/** Mean grid MSE over tasks after `steps` adaptation steps from p. */
export function meanAdaptedError(p: Params, tasks: { task: SineTask; support: Points }[], steps: number): number {
  let total = 0
  for (const { task, support } of tasks) {
    const q = adaptParams(p, column(support.x), column(support.y), steps)
    const c = predictGrid(q)
    const target = truth(task)
    total += c.reduce((a, v, i) => a + (v - (target[i] ?? 0)) ** 2, 0) / c.length
  }
  return total / Math.max(1, tasks.length)
}

/** Meta-train an initialisation of the network by one method. */
export function metaTrain(o: MetaOptions, progress?: (fraction: number) => void): MetaResult {
  let p = initialParams(o.seed)
  const reptile = o.method === 'reptile'
  const opt = reptile ? sgd({ learningRate: 1 }) : adam({ learningRate: o.outerRate })
  let state = opt.init(p)
  const every = o.evaluateEvery ?? 0
  const evalTasks = every > 0 ? heldOutTasks(o.evaluationTasks ?? 10, o.k) : []
  const at: number[] = []
  const heldOut: number[] = []
  const evaluate = (it: number) => {
    at.push(it)
    heldOut.push(meanAdaptedError(p, evalTasks, o.innerSteps))
  }
  if (every > 0) evaluate(0)
  for (let it = 0; it < o.iterations; it++) {
    const batch = Array.from({ length: o.metaBatch }, (_, b) => {
      const key = keyFromPath(o.seed, 2, it, b)
      const pts = taskPoints(sampleTask(key), foldIn(key, 1), 2 * o.k)
      return {
        sx: column(pts.x.slice(0, o.k)),
        sy: column(pts.y.slice(0, o.k)),
        qx: column(pts.x.slice(o.k)),
        qy: column(pts.y.slice(o.k)),
      }
    })
    let g: Params
    if (o.method === 'maml') {
      g = grad((q: Params) =>
        div(
          batch.map((t) => mse(adaptParams(q, t.sx, t.sy, o.innerSteps), t.qx, t.qy)).reduce((a, b) => add(a, b)),
          o.metaBatch,
        ),
      )(p)
    } else if (o.method === 'fomaml') {
      const gs = batch.map((t) => grad((r: Params) => mse(r, t.qx, t.qy))(adaptParams(p, t.sx, t.sy, o.innerSteps)))
      g = averageTrees(gs)
    } else if (o.method === 'reptile') {
      const eps = o.outerRate * (1 - it / o.iterations)
      // The Reptile direction θ − φ̄, scaled by ε, used as the gradient of a unit-rate SGD step.
      const adapted = batch.map((t) => adaptParams(p, t.sx, t.sy, o.innerSteps))
      g = scaleTree(subTrees(p, averageTrees(adapted)), eps)
    } else {
      g = grad((q: Params) =>
        div(
          batch.map((t) => add(mse(q, t.sx, t.sy), mse(q, t.qx, t.qy))).reduce((a, b) => add(a, b)),
          2 * o.metaBatch,
        ),
      )(p)
    }
    const u = opt.update(g, state, p)
    state = u.state
    p = applyUpdates(p, u.updates) as Params
    if (every > 0 && (it + 1) % every === 0) evaluate(it + 1)
    if (progress && (it + 1) % 50 === 0) progress((it + 1) / o.iterations)
  }
  return { params: p, at, heldOut }
}

type Tree = Params | Value | readonly Tree[] | { readonly [k: string]: Tree }

const isLeaf = (t: unknown): t is Value => typeof t === 'object' && t !== null && 'shape' in t

const averageTrees = (ts: readonly Params[]): Params =>
  treeMap(
    (...ls) =>
      div(
        ls.reduce((a, b) => add(a, b)),
        ls.length,
      ),
    ...(ts as [Params, ...Params[]]),
  )
const subTrees = (a: Params, b: Params): Params => treeMap((x, y) => sub(x, y), a, b)
const scaleTree = (a: Params, s: number): Params => treeMap((x) => mul(s, x), a)

/** Parameters as nested plain arrays, to cross the worker boundary. */
export const toPlain = (p: Params): unknown => mapPlain(p as Tree)
/** Parameters back from {@link toPlain}. */
export const fromPlain = (plain: unknown): Params => unPlain(plain) as Params

function mapPlain(t: Tree): unknown {
  if (isLeaf(t)) return { leaf: toArray(t) }
  if (Array.isArray(t)) return t.map((v) => mapPlain(v as Tree))
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(t as object)) out[k] = mapPlain(v as Tree)
  return out
}

function unPlain(t: unknown): unknown {
  if (Array.isArray(t)) return t.map(unPlain)
  const o = t as Record<string, unknown>
  if ('leaf' in o) return tensor(o['leaf'] as number[])
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(o)) out[k] = unPlain(v)
  return out
}
