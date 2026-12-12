import { foldIn, normal, type Key } from 'omai-engine/random'
import { dict, real } from 'omai-engine/space'
import { linspace, toFlat } from 'omai-engine/tensor'
import { SVM_TABLE_DATA } from './svm-tables'

/**
 * The SVM tuning tables, as data: the cross-validated error of an RBF support vector machine (and its spread over the
 * folds) on a 21 by 21 grid of log10 C in [-2, 3] and log10 gamma in [-3, 2], steps of 1/4, on seven small binary
 * tasks, by ten repeats of stratified 5-fold cross-validation. The first task, iris (versicolor against virginica),
 * is the surface the search figures of this sub-chapter run on. Tabulated once (the aifn-methods tables, copied).
 */
export const SVM_TABLES: {
  readonly logC: readonly number[]
  readonly logGamma: readonly number[]
  readonly tasks: readonly {
    readonly name: string
    readonly description: string
    readonly error: readonly (readonly number[])[]
    readonly sd: readonly (readonly number[])[]
  }[]
} = SVM_TABLE_DATA

const IRIS = SVM_TABLES.tasks[0]
const LOG_C = SVM_TABLES.logC
const LOG_GAMMA = SVM_TABLES.logGamma

/** The search space in the surface's coordinates: log10 C and log10 γ, each searched uniformly. */
export const SVM_SPACE = dict({
  logC: real(-2, 3, { label: 'log₁₀ C' }),
  logGamma: real(-3, 2, { label: 'log₁₀ γ' }),
})

/** The lower and upper corners of the box, as [log10 C, log10 γ]. */
export const SVM_LO = [-2, -3] as const
export const SVM_HI = [3, 2] as const

/** The cell of a coordinate on an equally spaced axis (clamped to the axis): its lower node and the position in it. */
function cell(axis: readonly number[], x: number) {
  const n = axis.length
  const h = axis[1] - axis[0]
  const t = (Math.min(Math.max(x, axis[0]), axis[n - 1]) - axis[0]) / h
  const i = Math.min(Math.floor(t), n - 2)
  return { i, u: t - i }
}

/** A task's table interpolated bilinearly at (log10 C, log10 γ); a point outside the box is moved onto it. */
export function tableValue(error: readonly (readonly number[])[], logC: number, logGamma: number): number {
  const { i, u } = cell(LOG_C, logC)
  const { i: j, u: v } = cell(LOG_GAMMA, logGamma)
  return (
    (1 - u) * (1 - v) * error[i][j] +
    u * (1 - v) * error[i + 1][j] +
    (1 - u) * v * error[i][j + 1] +
    u * v * error[i + 1][j + 1]
  )
}

/** The surface's error at a point of the box, without evaluation noise. */
export const svmError = (logC: number, logGamma: number): number => tableValue(IRIS.error, logC, logGamma)

/** The lowest error in the table, the value a search is measured against (0.040, at log C = 1, log γ = -2). */
export const SVM_BEST: number = Math.min(...IRIS.error.flat())

/**
 * The surface with Gaussian evaluation noise of standard deviation `noise`, standing for the variance of a validation
 * estimate: one draw per key, so the same key gives the same score.
 */
export function svmNoisyError(noise: number): (logC: number, logGamma: number, key: Key) => number {
  return (logC, logGamma, key) =>
    noise > 0
      ? svmError(logC, logGamma) + noise * (toFlat(normal(foldIn(key, 0), [1]))[0] ?? 0)
      : svmError(logC, logGamma)
}

/**
 * The surface on an m by m grid for a heatmap: axes in the box's coordinates and z[j][i] the error at
 * (cAxis[i], gammaAxis[j]).
 */
export function svmRaster(m = 81) {
  const cAxis = toFlat(linspace(SVM_LO[0], SVM_HI[0], m))
  const gammaAxis = toFlat(linspace(SVM_LO[1], SVM_HI[1], m))
  const z = gammaAxis.map((g) => cAxis.map((c) => svmError(c, g)))
  return { cAxis, gammaAxis, z }
}

/** The running minimum of a sequence of errors: entry t is the best of the first t + 1. */
export function bestSoFar(errors: readonly number[]): number[] {
  const out: number[] = []
  errors.forEach((e, t) => out.push(t === 0 ? e : Math.min(out[t - 1], e)))
  return out
}
