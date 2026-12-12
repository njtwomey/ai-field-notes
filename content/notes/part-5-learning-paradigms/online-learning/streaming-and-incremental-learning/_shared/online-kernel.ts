/**
 * Online kernel regression on a noisy sine stream, composed from engine calls for the figure of
 * `online-kernel-learning`. The stream has inputs x_t uniform on [-3, 3] and targets y_t = sin(2 x_t) + noise. Three
 * online learners see it one example at a time, each predicting x_t before it learns (x_t, y_t):
 * - NORMA (engine `normaAlgorithm`) with an unbounded expansion;
 * - NORMA truncated to the last `budget` centres;
 * - kernel recursive least squares (engine `krlsAlgorithm`) whose dictionary admits an input only when the
 *   approximate-linear-dependence test finds it novel, up to `budget` centres;
 * - online gradient descent (engine `onlineGradientDescent`) on random Fourier features (engine
 *   `randomFourierFeatures`), a linear model with `features` weights.
 * All three use the RBF kernel of length scale {@link LENGTH_SCALE}. The comparator is kernel ridge regression (engine
 * `kernelRidge`) fitted to the whole stream in hindsight.
 */
import {
  kernelRidge,
  krlsAlgorithm,
  krlsDefaults,
  krlsPredict,
  type KrlsState,
  normaAlgorithm,
  normaDefaults,
  type NormaState,
} from 'omai-engine/kernel-methods'
import { randomFourierFeatures, rbfKernel } from 'omai-engine/kernels'
import { onlineGradientDescent } from 'omai-engine/optim'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The RBF length scale l of every learner: k(x, x') = exp(-(x - x')^2 / (2 l^2)). */
export const LENGTH_SCALE = 0.5
/** The engine's `gamma` for the same kernel, exp(-gamma (x - x')^2). */
export const GAMMA = 1 / (2 * LENGTH_SCALE * LENGTH_SCALE)
/** The input range of the stream. */
export const X_RANGE = [-3, 3] as const

/** The noiseless target of the stream. */
export const target = (x: number): number => Math.sin(2 * x)

/** A noisy sine stream of `n` examples, seeded. */
export function sineStream(seed: number, n: number, noise: number): { x: number[]; y: number[] } {
  const u = toFlat(uniform(keyFromPath(seed, 1), [n]))
  const e = toFlat(normal(keyFromPath(seed, 2), [n]))
  const x = Array.from(u, (v) => X_RANGE[0] + (X_RANGE[1] - X_RANGE[0]) * v)
  return { x, y: x.map((v, i) => target(v) + noise * (e[i] ?? 0)) }
}

/** What the figure needs from one online learner: its errors and a way to draw it after any step. */
export interface OnlineTrace {
  /** The squared error (f_t(x_t) - y_t)^2 of each example, predicted before it was learnt. */
  readonly squaredErrors: number[]
  /** The running sum of `squaredErrors`. */
  readonly cumulative: number[]
  /** The predictions on `grid` after `t` examples (t from 0). */
  readonly fitAt: (t: number, grid: readonly number[]) => number[]
  /** The centres of the expansion after `t` examples, with their coefficients (empty for the feature model). */
  readonly centresAt: (t: number) => { x: number[]; coef: number[] }
}

const running = (v: readonly number[]): number[] => {
  let s = 0
  return v.map((e) => (s += e))
}

/** NORMA with squared loss, step size eta / sqrt(t), weight decay lambda, and at most `budget` centres. */
export function normaTrace(
  data: { x: number[]; y: number[] },
  options: { budget: number; eta: number; lambda: number },
): OnlineTrace {
  const n = data.x.length
  const alg = normaAlgorithm(
    { x: data.x.map((v) => [v]), y: data.y },
    { ...normaDefaults, loss: 'squared', kernel: 'rbf', gamma: GAMMA, ...options, epochs: 1 },
  )
  const states: NormaState[] = []
  for (const { state } of iterate(alg, { seed: 0, maxSteps: n })) states.push(state)
  // State t + 1 holds the error of example t, made before the update.
  const squaredErrors = states.slice(1).map((s) => s.error * s.error)
  const kernel = rbfKernel({ lengthScale: LENGTH_SCALE })
  const centresAt = (t: number) => {
    const s = states[Math.max(0, Math.min(t, states.length - 1))] as NormaState
    return { x: s.centres.map((c) => c[0] ?? 0), coef: s.coef }
  }
  return {
    squaredErrors,
    cumulative: running(squaredErrors),
    centresAt,
    fitAt: (t, grid) => {
      const { x, coef } = centresAt(t)
      if (x.length === 0) return grid.map(() => 0)
      const k = toArray(
        kernel.k(
          grid.map((g) => [g]),
          x.map((c) => [c]),
        ),
      ) as number[][]
      return k.map((row) => row.reduce((s, v, j) => s + v * (coef[j] ?? 0), 0))
    },
  }
}

/** Kernel recursive least squares with the approximate-linear-dependence test and at most `budget` centres. */
export function krlsTrace(
  data: { x: number[]; y: number[] },
  options: { budget: number; threshold: number },
): OnlineTrace {
  const n = data.x.length
  const hyper = {
    ...krlsDefaults,
    criterion: 'ald' as const,
    budget: options.budget,
    aldThreshold: options.threshold,
    kernel: 'rbf' as const,
    gamma: GAMMA,
  }
  const alg = krlsAlgorithm({ x: data.x.map((v) => [v]), y: data.y }, hyper)
  const states: KrlsState[] = []
  for (const { state } of iterate(alg, { seed: 0, maxSteps: n })) states.push(state)
  const squaredErrors = states.slice(1).map((s) => s.error * s.error)
  const at = (t: number) => states[Math.max(0, Math.min(t, states.length - 1))] as KrlsState
  return {
    squaredErrors,
    cumulative: running(squaredErrors),
    centresAt: (t) => {
      const s = at(t)
      return { x: s.dictionary.map((c) => c[0] ?? 0), coef: s.alpha }
    },
    fitAt: (t, grid) => {
      const s = at(t)
      if (s.dictionary.length === 0) return grid.map(() => 0)
      return Array.from(
        toFlat(
          krlsPredict(
            s,
            grid.map((g) => [g]),
            hyper,
          ),
        ),
      )
    },
  }
}

/** Online gradient descent on the squared loss of a linear model over `features` random Fourier features. */
export function fourierTrace(
  data: { x: number[]; y: number[] },
  options: { features: number; rate: number; seed: number },
): OnlineTrace {
  const map = randomFourierFeatures({
    inputDim: 1,
    nComponents: options.features,
    kernel: rbfKernel({ lengthScale: LENGTH_SCALE }),
    key: keyFromPath(options.seed, 3),
  })
  const z = toArray(map.transform(data.x.map((v) => [v]))) as number[][]
  const learner = onlineGradientDescent({ learningRate: (t) => options.rate / Math.sqrt(t) })
  let state = learner.init(options.features)
  const weights: Float64Array[] = [learner.play(state)]
  const squaredErrors: number[] = []
  z.forEach((row, i) => {
    const w = learner.play(state)
    const error = row.reduce((s, v, j) => s + v * (w[j] ?? 0), 0) - (data.y[i] ?? 0)
    squaredErrors.push(error * error)
    // The gradient of (1/2)(w . z - y)^2 is (w . z - y) z.
    state = learner.update(
      state,
      Float64Array.from(row, (v) => error * v),
      i + 1,
    )
    weights.push(learner.play(state))
  })
  return {
    squaredErrors,
    cumulative: running(squaredErrors),
    centresAt: () => ({ x: [], coef: [] }),
    fitAt: (t, grid) => {
      const w = weights[Math.max(0, Math.min(t, weights.length - 1))] as Float64Array
      const zg = toArray(map.transform(grid.map((g) => [g]))) as number[][]
      return zg.map((row) => row.reduce((s, v, j) => s + v * (w[j] ?? 0), 0))
    },
  }
}

/** Kernel ridge regression fitted to the whole stream: its squared errors on the stream and its curve. */
export function hindsight(
  data: { x: number[]; y: number[] },
  alpha: number,
): { squaredErrors: number[]; cumulative: number[]; fit: (grid: readonly number[]) => number[] } {
  const fitted = kernelRidge.with({ kernel: 'rbf', gamma: GAMMA, alpha }).fit({ x: data.x.map((v) => [v]), y: data.y })
  const predict = (xs: readonly number[]) => Array.from(toFlat(fitted.predict(xs.map((v) => [v]))))
  const squaredErrors = predict(data.x).map((p, i) => (p - (data.y[i] ?? 0)) ** 2)
  return { squaredErrors, cumulative: running(squaredErrors), fit: predict }
}
