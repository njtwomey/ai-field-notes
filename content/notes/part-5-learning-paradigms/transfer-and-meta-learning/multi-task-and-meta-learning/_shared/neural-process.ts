/**
 * A conditional neural process (Garnelo et al., 2018) trained on functions drawn from a Gaussian process, for the figure
 * of `bayesian-meta-learning` (NeuralProcess). Composed from engine calls: tasks are engine `gpFunctionTasks` draws, the
 * model is the engine `neuralProcess` (mean aggregation), trained by `neuralProcessAlgorithm` (the loss
 * `neuralProcessLoss`, Adam). The exact GP posterior it is compared with is the engine `gpRegression`.
 *
 * Every task is a function f ~ GP(0, k) on [−2, 2] with the RBF kernel of length scale LENGTH_SCALE and unit variance,
 * observed with Gaussian noise of standard deviation NOISE. The encoder maps each context pair (x, y) to a vector
 * r_i ∈ R^32; their mean r is the task representation; the decoder maps (x*, r) to a predictive mean and standard
 * deviation.
 */
import { gpFunctionTasks } from 'omai-engine/datasets'
import { gpRegression } from 'omai-engine/gp'
import { rbfKernel } from 'omai-engine/kernels'
import { type NeuralProcess, neuralProcess, neuralProcessAlgorithm, type Params } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { type Key, keyFromPath } from 'omai-engine/random'
import { tensor, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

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

/** A task: inputs and targets of one function drawn from the GP. */
export interface Task {
  readonly x: number[]
  readonly y: number[]
}

const tasksWith = (noise: number, n = TASK_POINTS) =>
  gpFunctionTasks({ kernel: rbfKernel({ lengthScale: LENGTH_SCALE }), noise, range: X_RANGE, n })

/**
 * Draw a function from GP(0, rbf(LENGTH_SCALE)) at the inputs `at` (or at `n` uniform inputs on X_RANGE) and add
 * observation noise of standard deviation `noise` (NOISE by default; 0 gives the function itself).
 */
export function sampleGpTask(key: Key, n: number, at?: readonly number[], noise = NOISE): Task {
  const d = tasksWith(noise, Math.max(1, n)).sample(key, at ? { at: at.map((v) => [v]) } : {})
  return { x: Array.from(toFlat(d.x)), y: Array.from(toFlat(d.y)) }
}

/** The conditional neural process: encoder [2, 32, 32, 32] and decoder [33, 32, 32, 2], ReLU units. */
export function networks(seed: number): NeuralProcess {
  return neuralProcess({
    xDim: 1,
    yDim: 1,
    hidden: HIDDEN,
    representation: REPRESENTATION,
    key: keyFromPath(seed, 61),
  })
}

/** Parameters of both networks. */
export type NpParams = { encoder: Params; decoder: Params }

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
  const model = networks(o.seed)
  const tasks = tasksWith(NOISE)
  const run = neuralProcessAlgorithm({
    model,
    sampleTask: (key) => tasks.sample(key),
    iterations: o.steps,
    batch: o.batch,
    contextSize: [1, MAX_CONTEXT],
    optimiser: adam({ learningRate: o.rate }),
  })
  let last: { params: Params; history: readonly { loss: number }[] } = { params: model.params, history: [] }
  for (const { t, state } of iterate(run, { maxSteps: o.steps, key: keyFromPath(o.seed, 63) })) {
    last = state
    if (progress && t > 0 && t % 50 === 0) progress(t / o.steps)
  }
  return { params: last.params as NpParams, losses: last.history.map((h) => h.loss) }
}

const column = (v: readonly number[]) => tensor(v.map((u) => [u]))

/** The neural process's predictive mean and standard deviation of y at `at`, given one task's context. */
export function predictNeuralProcess(
  model: NeuralProcess,
  p: NpParams,
  context: Task,
  at: readonly number[],
): { mean: number[]; sd: number[] } {
  const r = model.apply(p, { x: column(context.x), y: column(context.y) }, column(at))
  return { mean: Array.from(toFlat(r.mean)), sd: Array.from(toFlat(r.std)) }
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
