/**
 * The full-batch showcase's run, composed from omai-engine calls: a small MLP (`mlp`, tanh, GELU or ReLU) fitted from
 * one set of initial weights by full-batch L-BFGS (`lbfgsAlgorithm` stepped by `iterate`, whose state gives each
 * iteration's line search and curvature pair), full-batch gradient descent, and minibatch Adam and SGD (`sgd`,
 * `adam`, `applyUpdates` of `valueAndGrad` gradients), on a 2-d two-class set (mean binary cross-entropy of one
 * logit) or a 1-d regression curve (mean squared error), plus (λ/2)‖W‖² over the weight matrices. Each optimiser
 * records the full objective, the gradient norm and the full-data gradient evaluations every iteration, and the flat
 * parameters at about 60 checkpoints. Plain arrays only, so the run crosses from the worker as it is.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { circles, curve, moons, spirals, xor } from 'omai-engine/datasets'
import { binaryCrossEntropyWithLogits, mse } from 'omai-engine/losses'
import { GELU, mlp, ReLU, Tanh, type Params } from 'omai-engine/nn'
import { adam, applyUpdates, globalNorm, lbfgsAlgorithm, sgd } from 'omai-engine/optim'
import { foldIn, keyFromPath, permutation } from 'omai-engine/random'
import {
  add,
  div,
  exp,
  greater,
  item,
  mul,
  pow,
  ravel,
  reshape,
  sin,
  square,
  sum,
  take,
  tensor,
  toArray,
  toFlat,
  type Value,
  where,
} from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export type FullBatchData = 'moons' | 'circles' | 'xor' | 'spirals' | 'sine' | 'sinc' | 'cubic' | 'step' | 'bump'
export type Activation = 'tanh' | 'gelu' | 'relu'
export type ComparisonOptimiser = 'lbfgs' | 'gradient-descent' | 'adam' | 'sgd'
export const COMPARISON_OPTIMISERS: readonly ComparisonOptimiser[] = ['lbfgs', 'gradient-descent', 'adam', 'sgd']

/** What one run needs (plain data, so it crosses to the worker). */
export interface FullBatchInput {
  readonly data: FullBatchData
  readonly width: number
  readonly depth: number
  readonly activation: Activation
  readonly optimisers: readonly ComparisonOptimiser[]
  readonly iterations: number
  readonly memory: number
  readonly tolerance: number
  readonly gdStep: number
  readonly adamStep: number
  readonly sgdStep: number
  readonly batchSize: number
  readonly l2: number
  readonly seed: number
}

export interface OptimiserRun {
  readonly optimiser: ComparisonOptimiser
  readonly iteration: number[]
  /** The full training objective at each iteration. */
  readonly loss: number[]
  /** Full-data gradient evaluations so far. */
  readonly evaluations: number[]
  readonly gradNorm: number[]
  readonly checkpoints: { readonly iteration: number; readonly theta: number[] }[]
  /** Wall time of the steps alone (records of the minibatch methods left out), in milliseconds. */
  readonly ms: number
  readonly stop: string
  /** L-BFGS, per iteration from 1: the accepted step length, the line search's evaluations and the pair's sᵀy. */
  readonly stepSize: number[]
  readonly lineEvaluations: number[]
  readonly curvature: number[]
  readonly skipped: boolean[]
}

export interface FullBatchRun {
  readonly input: FullBatchInput
  readonly task: 'classification' | 'regression'
  readonly parameterCount: number
  readonly runs: OptimiserRun[]
}

/** The datasets: label, task, and how to draw them. */
export const DATASETS: Record<FullBatchData, { label: string; task: 'classification' | 'regression' }> = {
  moons: { label: 'two moons', task: 'classification' },
  circles: { label: 'two circles', task: 'classification' },
  xor: { label: 'XOR', task: 'classification' },
  spirals: { label: 'two spirals', task: 'classification' },
  sine: { label: 'sin x on [−3, 3]', task: 'regression' },
  sinc: { label: 'sinc on [−3, 3]', task: 'regression' },
  cubic: { label: 'x³ on [−1.5, 1.5]', task: 'regression' },
  step: { label: 'a step on [−1, 1]', task: 'regression' },
  bump: { label: 'a bump exp(−8x²) on [−1, 1]', task: 'regression' },
}

/** The rows of a dataset (one fixed draw per name, so the page and the worker see the same points). */
export function fullBatchData(name: FullBatchData): { x: number[][]; y: number[] } {
  const key = keyFromPath(0, 'lab-full-batch-data', name)
  const read = (d: { data: { x: Value; y: Value } }) => ({ x: toArray(d.data.x) as number[][], y: toFlat(d.data.y) })
  switch (name) {
    case 'moons':
      return read(generate(moons, { knobs: { n: 200, noise: 0.15 }, key }))
    case 'circles':
      return read(generate(circles, { knobs: { n: 200, noise: 0.08, factor: 0.5 }, key }))
    case 'xor':
      return read(generate(xor, { knobs: { n: 200, noise: 0.45 }, key }))
    case 'spirals':
      return read(generate(spirals, { knobs: { n: 200, noise: 0.03, arms: 2 }, key }))
    case 'sine':
      return read(curve(key, { fn: (x) => sin(x), range: [-3, 3], n: 80, noise: 0.1 }))
    case 'sinc':
      // sin(πx)/(πx), the uniform design never hits 0 exactly.
      return read(
        curve(key, { fn: (x) => div(sin(mul(x, Math.PI)), mul(x, Math.PI)), range: [-3, 3], n: 80, noise: 0.05 }),
      )
    case 'cubic':
      return read(curve(key, { fn: (x) => pow(x, 3), range: [-1.5, 1.5], n: 80, noise: 0.1 }))
    case 'step':
      return read(curve(key, { fn: (x) => where(greater(x, 0), 1, 0), range: [-1, 1], n: 80, noise: 0.1 }))
    case 'bump':
      return read(curve(key, { fn: (x) => exp(mul(square(x), -8)), range: [-1, 1], n: 80, noise: 0.05 }))
  }
}

/** The network: `depth` hidden layers of `width` units and one output, with its initial weights from the seed. */
export function fullBatchModel(inputs: number, width: number, depth: number, activation: Activation, seed: number) {
  const make = activation === 'tanh' ? () => new Tanh() : activation === 'gelu' ? () => new GELU() : () => new ReLU()
  return mlp([inputs, ...new Array<number>(depth).fill(width), 1], {
    activation: make,
    key: keyFromPath(seed, 'lab-full-batch-model'),
  })
}

/** The weight matrices of a parameter tree (biases left out of the penalty). */
function weightsOf(tree: Params): Value[] {
  const out: Value[] = []
  for (const [k, v] of Object.entries(tree)) {
    if (v === undefined || v === null || typeof v !== 'object') continue
    if ('shape' in v) {
      if (k === 'weight') out.push(v as Value)
    } else out.push(...weightsOf(v as Params))
  }
  return out
}

/** Train each chosen optimiser from the same start; yields the share done and returns every optimiser's record. */
export function* fullBatchRun(input: FullBatchInput): Generator<number, FullBatchRun> {
  const data = fullBatchData(input.data)
  const task = DATASETS[input.data].task
  const n = data.x.length
  const d = data.x[0]?.length ?? 1
  const X = tensor(data.x)
  const Y = tensor(data.y)
  const model = fullBatchModel(d, input.width, input.depth, input.activation, input.seed)
  const p0 = model.params
  const theta0 = ravel(p0).flat
  const apply = (q: Params, x: Value) => reshape(model.apply(q, x), [x.shape[0] ?? 0])
  const dataLoss = (q: Params, x: Value, y: Value) =>
    task === 'classification' ? binaryCrossEntropyWithLogits(apply(q, x), y) : mse(apply(q, x), y)
  const penalty = (q: Params) => {
    let s: Value = tensor(0)
    for (const w of weightsOf(q)) s = add(s, sum(square(w)))
    return mul(s, input.l2 / 2)
  }
  const objective = (q: Params, x: Value = X, y: Value = Y) => add(dataLoss(q, x, y), penalty(q))
  const every = Math.max(1, Math.round(input.iterations / 60))
  const total = input.iterations * input.optimisers.length
  const root = keyFromPath(input.seed, 'lab-full-batch-run')
  const runs: OptimiserRun[] = []

  for (const [o, optimiser] of input.optimisers.entries()) {
    const run: OptimiserRun = {
      optimiser,
      iteration: [],
      loss: [],
      evaluations: [],
      gradNorm: [],
      checkpoints: [],
      ms: 0,
      stop: 'iterations',
      stepSize: [],
      lineEvaluations: [],
      curvature: [],
      skipped: [],
    }
    let ms = 0
    let stop = 'iterations'
    const record = (
      k: number,
      value: number,
      norm: number,
      evaluations: number,
      theta: () => number[],
      last: boolean,
    ) => {
      run.iteration.push(k)
      run.loss.push(value)
      run.gradNorm.push(norm)
      run.evaluations.push(evaluations)
      if (k % every === 0 || last) run.checkpoints.push({ iteration: k, theta: theta() })
    }
    const done = o * input.iterations

    if (optimiser === 'lbfgs') {
      const it = iterate(
        lbfgsAlgorithm((q) => objective(q as Params), p0, { memory: input.memory, gradTol: input.tolerance }),
        { seed: 0, maxSteps: input.iterations + 1 },
      )
      for (;;) {
        const t0 = performance.now()
        const r = it.next()
        ms += performance.now() - t0
        if (r.done) break
        const { t, state, status } = r.value
        const last = status !== undefined || t >= input.iterations
        if (t > 0) {
          run.stepSize.push(state.lineSearch?.alpha ?? state.step)
          run.lineEvaluations.push(state.lineSearch?.evaluations ?? 1)
          run.curvature.push(state.curvature?.sy ?? Number.NaN)
          run.skipped.push(!(state.curvature?.used ?? false))
        }
        const g = state.grad
        let g2 = 0
        for (const v of g) g2 += v * v
        record(t, state.value, Math.sqrt(g2), state.ngev, () => Array.from(state.x), last)
        if (status !== undefined) stop = state.stop?.message ?? status
        if (t % 10 === 0) yield (done + t) / total
        if (last) break
      }
    } else {
      // Gradient descent on the whole set; Adam and SGD on minibatches of a fresh permutation each epoch.
      const minibatch = optimiser !== 'gradient-descent'
      const transform =
        optimiser === 'adam'
          ? adam({ learningRate: input.adamStep })
          : sgd({ learningRate: optimiser === 'sgd' ? input.sgdStep : input.gdStep })
      const B = Math.max(1, Math.min(n, input.batchSize))
      const perEpoch = Math.ceil(n / B)
      let order: number[] = []
      let params = p0
      let optState = transform.init(params)
      const full = valueAndGrad((q: Params) => objective(q))
      for (let k = 0; k <= input.iterations; k++) {
        // The full objective and gradient at the current parameters (a gradient-descent step reuses them).
        const t0 = performance.now()
        const { value, grad } = full(params)
        if (!minibatch) ms += performance.now() - t0
        const v = item(value)
        const norm = item(globalNorm(grad))
        const evaluations = minibatch ? (k * B) / n : k + 1
        const finished = k === input.iterations || norm < input.tolerance || !Number.isFinite(v)
        const q = params
        record(k, v, norm, evaluations, () => Array.from(ravel(q).flat), finished)
        if (finished) {
          if (norm < input.tolerance) stop = 'gradient norm below tolerance'
          else if (!Number.isFinite(v)) stop = 'diverged'
          break
        }
        const t1 = performance.now()
        let g = grad
        if (minibatch) {
          const j = k % perEpoch
          if (j === 0) order = toFlat(permutation(foldIn(foldIn(root, o), k / perEpoch), n))
          const idx = order.slice(j * B, Math.min(n, (j + 1) * B))
          g = valueAndGrad((p: Params) => objective(p, take(X, idx), take(Y, idx)))(params).grad
        }
        const { updates, state } = transform.update(g, optState, params)
        params = applyUpdates(params, updates) as Params
        optState = state
        ms += performance.now() - t1
        if (k % 10 === 0) yield (done + k) / total
      }
    }
    runs.push({ ...run, ms, stop })
  }
  return { input, task, parameterCount: theta0.length, runs: runs.map((r) => ({ ...r })) }
}
