/**
 * A conditional neural process (Garnelo et al., 2018) trained on functions drawn from a Gaussian process, for the figure
 * of `bayesian-meta-learning` (NeuralProcess). It stands in for the engine's missing neural-process model
 * (OMAI_ENGINE_GAPS.md, multi-task-and-meta-learning-2) and is composed from engine calls: tasks are GP draws
 * (`rbfKernel`, `gram`, `choleskyJitter`), the encoder and decoder are engine `mlp`s, the loss is the engine
 * `gaussianNll` and the optimiser `adam`. The exact GP posterior it is compared with is the engine `gpRegression`.
 *
 * Every task is a function f ~ GP(0, k) on [−2, 2] with the RBF kernel of length scale LENGTH_SCALE and unit variance,
 * observed with Gaussian noise of standard deviation NOISE. The encoder maps each context pair (x, y) to a vector
 * r_i ∈ R^32; their mean r is the task representation; the decoder maps (x*, r) to a predictive mean and standard
 * deviation.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { gpRegression } from 'omai-engine/gp'
import { gram, rbfKernel } from 'omai-engine/kernels'
import { gaussianNll } from 'omai-engine/losses'
import { mlp, type Params, ReLU } from 'omai-engine/nn'
import { choleskyJitter } from 'omai-engine/numerics/linalg'
import { adam, applyUpdates } from 'omai-engine/optim'
import { foldIn, Generator, type Key, keyFromPath } from 'omai-engine/random'
import {
  add,
  concat,
  item,
  matmul,
  mean,
  mul,
  repeat,
  reshape,
  sliceAxis,
  softplus,
  tensor,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

/** Input range of every task. */
export const X_RANGE: readonly [number, number] = [-2, 2]
/** Length scale of the RBF kernel that generates the tasks. */
export const LENGTH_SCALE = 1
/** Standard deviation of the observation noise. */
export const NOISE = 0.05
/** Points drawn per training task; the context is a prefix of them and the targets are all of them. */
export const TASK_POINTS = 24
/** Largest context set seen in training. */
export const MAX_CONTEXT = 12
/** Context sizes at which the held-out likelihood is reported. */
export const CONTEXT_SIZES = [1, 2, 3, 4, 6, 8, 10, 12]
const HIDDEN = 32
const REPRESENTATION = 32
/** Floor of the predicted standard deviation, so the likelihood stays bounded. */
const MIN_SD = 0.01

/** A task: inputs and targets of one function drawn from the GP. */
export interface Task {
  readonly x: number[]
  readonly y: number[]
}

/**
 * Draw a function from GP(0, rbf(LENGTH_SCALE)) at the inputs `at` (or at `n` uniform inputs on X_RANGE) and add
 * observation noise of standard deviation `noise` (NOISE by default; 0 gives the function itself).
 */
export function sampleGpTask(key: Key, n: number, at?: readonly number[], noise = NOISE): Task {
  const g = new Generator(key)
  const [lo, hi] = X_RANGE
  const x = at ? [...at] : toFlat(g.uniform([n])).map((u) => lo + (hi - lo) * u)
  const { l } = choleskyJitter(
    gram(
      rbfKernel({ lengthScale: LENGTH_SCALE }),
      x.map((v) => [v]),
    ),
  )
  const f = toFlat(matmul(l, reshape(g.normal([x.length]), [x.length, 1])))
  const e = toFlat(g.normal([x.length]))
  return { x, y: f.map((v, i) => v + noise * (e[i] ?? 0)) }
}

/** The encoder and decoder networks; parameters live outside them. */
export function networks(seed: number) {
  const act = () => new ReLU()
  return {
    encoder: mlp([2, HIDDEN, HIDDEN, REPRESENTATION], { activation: act, key: keyFromPath(seed, 61) }),
    decoder: mlp([1 + REPRESENTATION, HIDDEN, HIDDEN, 2], { activation: act, key: keyFromPath(seed, 62) }),
  }
}

/** Parameters of both networks. */
export type NpParams = { encoder: Params; decoder: Params }

type Nets = ReturnType<typeof networks>

const column = (v: readonly number[]) => tensor(v.map((u) => [u]))

/**
 * Predictive means and standard deviations for `b` tasks at once: `cx`, `cy` are [b·c, 1] context columns (c per
 * task), `tx` the [b·m, 1] target inputs (m per task).
 */
function forward(nets: Nets, p: NpParams, b: number, c: number, cx: Value, cy: Value, m: number, tx: Value) {
  const r = nets.encoder.apply(p.encoder, concat([cx, cy], 1))
  const rep = mean(reshape(r, [b, c, REPRESENTATION]), 1)
  const out = nets.decoder.apply(p.decoder, concat([tx, repeat(rep, m, 0)], 1))
  const mu = sliceAxis(out, 1, 0, 1)
  const sd = add(MIN_SD, mul(1 - MIN_SD, softplus(sliceAxis(out, 1, 1, 2))))
  return { mu, sd }
}

/** Options of {@link trainNeuralProcess}. */
export interface NpOptions {
  readonly steps: number
  readonly batch: number
  readonly rate: number
  readonly seed: number
}

/**
 * Train the conditional neural process on GP draws by Adam on the negative log-likelihood of all of each task's points
 * given a random prefix of 1 to MAX_CONTEXT of them.
 */
export function trainNeuralProcess(
  o: NpOptions,
  progress?: (f: number) => void,
): { params: NpParams; losses: number[] } {
  const nets = networks(o.seed)
  let params: NpParams = { encoder: nets.encoder.params, decoder: nets.decoder.params }
  const opt = adam({ learningRate: o.rate })
  let state = opt.init(params)
  const losses: number[] = []
  for (let s = 0; s < o.steps; s++) {
    const key = keyFromPath(o.seed, 63, s)
    const c = 1 + Math.floor(MAX_CONTEXT * item(new Generator(foldIn(key, 0)).uniform([])))
    const tasks = Array.from({ length: o.batch }, (_, i) => sampleGpTask(foldIn(key, 1 + i), TASK_POINTS))
    const cx = column(tasks.flatMap((t) => t.x.slice(0, c)))
    const cy = column(tasks.flatMap((t) => t.y.slice(0, c)))
    const tx = column(tasks.flatMap((t) => t.x))
    const ty = column(tasks.flatMap((t) => t.y))
    const loss = (q: unknown) => {
      const { mu, sd } = forward(nets, q as NpParams, o.batch, c, cx, cy, TASK_POINTS, tx)
      return gaussianNll(mu, ty, mul(sd, sd), { full: true })
    }
    const { value, grad } = valueAndGrad(loss)(params)
    const u = opt.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as NpParams
    losses.push(item(value))
    if (progress && (s + 1) % 50 === 0) progress((s + 1) / o.steps)
  }
  return { params, losses }
}

/** The neural process's predictive mean and standard deviation of y at `at`, given one task's context. */
export function predictNeuralProcess(
  nets: Nets,
  p: NpParams,
  context: Task,
  at: readonly number[],
): { mean: number[]; sd: number[] } {
  const n = context.x.length
  const { mu, sd } = forward(nets, p, 1, n, column(context.x), column(context.y), at.length, column(at))
  return { mean: toFlat(mu), sd: toFlat(sd) }
}

/** The exact GP posterior predictive of y at `at` (function variance plus noise), the Bayes-optimal answer. */
export function predictGp(context: Task, at: readonly number[]): { mean: number[]; sd: number[] } {
  const fitted = gpRegression
    .with({ kernel: rbfKernel({ lengthScale: LENGTH_SCALE }), alpha: NOISE * NOISE, optimise: false })
    .fit({ x: context.x.map((v) => [v]), y: context.y })
  const { mean: m, std } = fitted.predictWithStd(at.map((v) => [v]))
  return { mean: toFlat(m), sd: toFlat(std).map((s) => Math.sqrt(s * s + NOISE * NOISE)) }
}

/** Mean log density of the targets under Gaussian predictions. */
export function meanLogLikelihood(pred: { mean: number[]; sd: number[] }, y: readonly number[]): number {
  let total = 0
  y.forEach((v, i) => {
    const s = pred.sd[i] ?? 1
    total += -0.5 * Math.log(2 * Math.PI * s * s) - (0.5 * (v - (pred.mean[i] ?? 0)) ** 2) / (s * s)
  })
  return total / y.length
}
