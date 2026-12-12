/** The regression problem of both figures of this note, so that they draw the same data sets. */
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage, type Tensor } from 'omai-engine/tensor'

/** Rows of the fresh sample on which the conditional error of a fitted model is measured. */
export const TEST = 5000
/** The root of the key paths both figures draw their data sets and fresh sample from. */
export const ROOT = 'naive-cv-intervals'
export const LEARNERS = ['least squares', '10-nearest neighbours'] as const

/** A data set: the inputs row-major as plain arrays (`rows` × `p`) and as omai tensors. */
export interface Drawn {
  readonly rows: number
  readonly p: number
  /** The inputs, row-major, `rows` × `p`. */
  readonly xs: Float64Array
  /** The targets, `rows` values. */
  readonly ys: Float64Array
  readonly x: Tensor
  readonly y: Tensor
}

/**
 * n rows of p standard-normal inputs with y = x₁ + … + x₅ + unit noise, drawn from the keys `[ROOT, ...path, 'x']` and
 * `[ROOT, ...path, 'e']`.
 */
export function draw(path: readonly (string | number)[], rows: number, p: number): Drawn {
  const xs = Float64Array.from(new Generator(keyFromPath(0, ROOT, ...path, 'x')).normal([rows, p]).data)
  const e = new Generator(keyFromPath(0, ROOT, ...path, 'e')).normal([rows]).data
  const ys = Float64Array.from({ length: rows }, (_, i) => {
    let v = e[i]
    for (let j = 0; j < Math.min(5, p); j++) v += xs[i * p + j]
    return v
  })
  return { rows, p, xs, ys, x: fromStorage(xs, [rows, p], 'float64'), y: fromStorage(ys, [rows], 'float64') }
}
