/**
 * The support vector regression study of the support-vector-regression note, composed from engine calls: a noisy sinc
 * sample from `sincCurve`, an epsilon-SVR with an RBF kernel fitted by `svr` (SMO on the dual), each training point's
 * dual coefficient β = α − α* and its place relative to the tube, and kernel ridge regression with the same kernel as
 * the squared-loss baseline.
 */
import { generate } from 'omai-engine/data'
import { sincCurve } from 'omai-engine/datasets'
import { kernelRidge } from 'omai-engine/kernel-methods'
import { rbfKernel } from 'omai-engine/kernels'
import { keyFromPath } from 'omai-engine/random'
import { svr } from 'omai-engine/svm'
import { fromStorage, linspace, toFlat } from 'omai-engine/tensor'

/** The sinc curve's domain and an even grid over it for drawing fits. */
export const SINC_RANGE: [number, number] = [-5, 5]
export const GRID = toFlat(linspace(SINC_RANGE[0], SINC_RANGE[1], 201))
const GRID_ROWS = GRID.map((v) => [v])

/** Where a training point lies: inside the tube (β = 0), on its edge (0 < |β| < C) or outside it (|β| = C). */
export type Position = 'inside' | 'edge' | 'outside'

/** The settings of one fit. */
export interface SvrSetting {
  readonly n: number
  readonly noise: number
  readonly seed: number
  readonly epsilon: number
  readonly C: number
  readonly lengthScale: number
}

/** Everything the figure draws for one setting. */
export interface SvrStudy {
  readonly x: number[]
  readonly y: number[]
  /** β_i = α_i − α_i*, the dual coefficient of each training point. */
  readonly coef: number[]
  readonly position: Position[]
  /** y_i − f(x_i). */
  readonly residual: number[]
  /** The true regression function and the two fits on {@link GRID}. */
  readonly truth: number[]
  readonly fit: number[]
  readonly ridge: number[]
  readonly support: number
  readonly atBound: number
  /** Root-mean-square distance from the true function over the grid. */
  readonly rmse: number
  readonly ridgeRmse: number
}

const rms = (a: number[], b: number[]) => Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0) / a.length)

/**
 * Fits epsilon-SVR and kernel ridge regression to one noisy sinc sample. The ridge penalty is 1/(2C), the weight that
 * the SVR objective ½‖f‖² + C Σ L_ε puts on ‖f‖² per unit of loss.
 *
 * @param s - Sample size, noise, seed, tube half-width, C and the RBF length-scale.
 * @returns The data, the dual coefficients, the fits and their errors.
 */
export function svrStudy(s: SvrSetting): SvrStudy {
  const { data, truth } = generate(sincCurve, { knobs: { n: s.n, noise: s.noise }, key: keyFromPath(0, s.seed) })
  const x = toFlat(data.x)
  const y = toFlat(data.y)
  const rows = x.map((v) => [v])
  const kernel = rbfKernel({ lengthScale: s.lengthScale })
  const model = svr.with({ kernel, C: s.C, epsilon: s.epsilon }).fit({ x: rows, y })
  const coef = new Array<number>(x.length).fill(0)
  model.params.supportIndex.forEach((i, k) => {
    coef[i] = model.params.coef[k] ?? 0
  })
  const fitted = toFlat(model.predict(rows))
  const position: Position[] = coef.map((c) =>
    c === 0 ? 'inside' : Math.abs(c) >= s.C * (1 - 1e-6) ? 'outside' : 'edge',
  )
  const ridgeModel = kernelRidge.with({ kernel, alpha: 1 / (2 * s.C) }).fit({ x: rows, y })
  const gridTensor = fromStorage(Float64Array.from(GRID), [GRID.length, 1], 'float64')
  const exact = truth.regressionFunction ? toFlat(truth.regressionFunction(gridTensor)) : GRID.map(() => NaN)
  const fit = toFlat(model.predict(GRID_ROWS))
  const ridge = toFlat(ridgeModel.predict(GRID_ROWS))
  return {
    x,
    y,
    coef,
    position,
    residual: y.map((v, i) => v - fitted[i]),
    truth: exact,
    fit,
    ridge,
    support: position.filter((p) => p !== 'inside').length,
    atBound: position.filter((p) => p === 'outside').length,
    rmse: rms(fit, exact),
    ridgeRmse: rms(ridge, exact),
  }
}

/** The epsilon-insensitive loss max(0, |r| − ε). */
export const epsilonInsensitive = (r: number, epsilon: number) => Math.max(0, Math.abs(r) - epsilon)
