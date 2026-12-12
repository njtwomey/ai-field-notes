/**
 * Stage-worker entry points for the sine meta-learning figures (see sine-meta.ts for the tasks, the network and the
 * methods). Inputs and results are plain arrays; parameters cross as nested arrays (`toPlain`).
 */
import { foldIn, keyFromPath } from 'omai-engine/random'
import {
  adaptParams,
  column,
  initialParams,
  INNER_RATE,
  type Method,
  metaTrain,
  predictGrid,
  sampleTask,
  taskPoints,
  toPlain,
  truth,
} from './sine-meta'

/** Meta-batch of every figure: two tasks per meta-update keeps a run near a second. */
export const META_BATCH = 2
/** Support (and query) points per training task. */
export const TRAIN_K = 10

/** Inner steps each method uses during meta-training. */
export const TRAIN_INNER: Record<Method, number> = { maml: 1, fomaml: 1, reptile: 5, pretrain: 0 }

/** Outer rates: Adam's rate for MAML, first-order MAML and pretraining; the initial ε for Reptile. */
export const OUTER_RATE: Record<Method, number> = { maml: 0.002, fomaml: 0.002, reptile: 1, pretrain: 0.002 }

export interface InitialisationsInput {
  readonly method: Method
  readonly iterations: number
  readonly seed: number
}

/** A meta-learned and a pretrained initialisation, as plain arrays. */
export function trainInitialisations(
  input: InitialisationsInput,
  progress: (f: number) => void,
): { meta: unknown; pretrained: unknown } {
  const common = { iterations: input.iterations, metaBatch: META_BATCH, k: TRAIN_K, seed: input.seed }
  const meta = metaTrain(
    { ...common, method: input.method, innerSteps: TRAIN_INNER[input.method], outerRate: OUTER_RATE[input.method] },
    (f) => progress(0.6 * f),
  )
  const pretrained = metaTrain({ ...common, method: 'pretrain', innerSteps: 0, outerRate: OUTER_RATE.pretrain }, (f) =>
    progress(0.6 + 0.4 * f),
  )
  return { meta: toPlain(meta.params), pretrained: toPlain(pretrained.params) }
}

export interface CurvesInput {
  readonly methods: Method[]
  readonly iterations: number
  /** Inner steps of every method during training and evaluation. */
  readonly innerSteps: number
  readonly seed: number
}

export interface Curve {
  readonly method: Method
  readonly at: number[]
  readonly heldOut: number[]
}

/** Held-out loss after `innerSteps` adaptation steps, every 100 iterations, for each method. */
export function trainingCurves(input: CurvesInput, progress: (f: number) => void): Curve[] {
  return input.methods.map((method, i) => {
    const r = metaTrain(
      {
        method,
        iterations: input.iterations,
        metaBatch: META_BATCH,
        k: TRAIN_K,
        innerSteps: input.innerSteps,
        outerRate: OUTER_RATE[method],
        seed: input.seed,
        evaluateEvery: 100,
        evaluationTasks: 10,
      },
      (f) => progress((i + f) / input.methods.length),
    )
    return { method, at: r.at, heldOut: r.heldOut }
  })
}

export interface CompareInput {
  readonly methods: Method[]
  readonly iterations: number
  readonly shots: number[]
  /** Adaptation steps at test time. */
  readonly steps: number
  /** Test tasks per number of shots. */
  readonly tasks: number
  readonly seed: number
}

export interface Comparison {
  readonly method: Method | 'scratch'
  /** Mean grid MSE after adaptation, one per number of shots. */
  readonly mean: number[]
  /** Half-width of the 95% interval, 1.96 s / √E. */
  readonly half: number[]
}

/**
 * Meta-train each method with its own inner steps, then adapt from each initialisation (and from a random one) on test
 * tasks with K support points for each K in `shots`, and report the mean grid MSE with a 95% interval. The same test
 * tasks and support sets are used for every method.
 */
export function compareSine(input: CompareInput, progress: (f: number) => void): Comparison[] {
  const inits = input.methods.map((method, i) => {
    const r = metaTrain(
      {
        method,
        iterations: input.iterations,
        metaBatch: META_BATCH,
        k: TRAIN_K,
        innerSteps: TRAIN_INNER[method],
        outerRate: OUTER_RATE[method],
        seed: input.seed,
      },
      (f) => progress((0.85 * (i + f)) / input.methods.length),
    )
    return { method: method as Method | 'scratch', params: r.params }
  })
  inits.push({ method: 'scratch', params: initialParams(input.seed) })
  const out = inits.map(({ method, params }) => {
    const mean: number[] = []
    const half: number[] = []
    for (const k of input.shots) {
      const errors = Array.from({ length: input.tasks }, (_, e) => {
        const key = keyFromPath(input.seed, 77, e)
        const task = sampleTask(key)
        const s = taskPoints(task, foldIn(key, k), k)
        const q = adaptParams(params, column(s.x), column(s.y), input.steps, INNER_RATE)
        const c = predictGrid(q)
        const target = truth(task)
        return c.reduce((a, v, i) => a + (v - (target[i] ?? 0)) ** 2, 0) / c.length
      })
      const m = errors.reduce((a, b) => a + b, 0) / errors.length
      const sd = Math.sqrt(errors.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, errors.length - 1))
      mean.push(m)
      half.push((1.96 * sd) / Math.sqrt(errors.length))
    }
    return { method, mean, half }
  })
  progress(1)
  return out
}
