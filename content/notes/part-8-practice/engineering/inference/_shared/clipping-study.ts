/**
 * The clipping-range study of the model-quantisation note: a symmetric b-bit quantiser with a chosen range [-c, c]
 * applied to unit-variance weights, its error split into rounding and clipping parts. The quantiser and its error are
 * omai-engine/nn's (quantise, dequantise, quantisationError); this module only fixes the range and splits the error.
 */
import { dequantise, quantisationError, quantise, quantParams, type QuantParams } from 'omai-engine/nn'
import { keyFromPath, laplace, normal } from 'omai-engine/random'
import { fromStorage, toFlat } from 'omai-engine/tensor'

export type WeightShape = 'gauss' | 'laplace' | 'outliers'

/** n unit-variance weights, fixed by the seed so that only the quantiser changes between renders. */
export function sampleWeights(shape: WeightShape, n = 5000, seed = 7): Float64Array {
  const key = (part: number) => keyFromPath(seed, part)
  if (shape === 'laplace') return Float64Array.from(toFlat(laplace(key(1), [n], 0, Math.SQRT1_2)))
  const w = Float64Array.from(toFlat(normal(key(0), [n])))
  if (shape === 'outliers') {
    // One weight in 200 is an outlier of about ±5 standard deviations.
    const jitter = toFlat(normal(key(2), [Math.ceil(n / 200)], { scale: 0.3 }))
    for (let i = 0; i < n; i += 200) w[i] = (i % 400 === 0 ? 1 : -1) * (5 + (jitter[i / 200] ?? 0))
  }
  return w
}

/**
 * The symmetric quantiser with range [-c, c]: scale s = c / (2^(b-1) - 1) and the restricted signed range
 * -(2^(b-1) - 1), ..., 2^(b-1) - 1, so that the grid is symmetric about zero.
 */
export function clippedParams(bits: number, c: number): QuantParams {
  const qp = quantParams([-c, c], { bits, symmetric: true })
  return { ...qp, qmin: -qp.qmax }
}

export interface ClippingError {
  s: number
  qmax: number
  /** Mean squared rounding error over the unclipped weights, where the s^2/12 model applies. */
  rounding: number
  /** Clipping error summed over the clipped weights, per weight. */
  clipping: number
  /** Total mean squared error per weight. */
  total: number
  sqnr: number
}

/** Quantise and dequantise the weights with range [-c, c], and split the squared error at |x| = c. */
export function clippingError(w: Float64Array, bits: number, c: number): ClippingError {
  const qp = clippedParams(bits, c)
  const x = fromStorage(w, [w.length], 'float64')
  const xq = dequantise(quantise(x, qp), qp)
  const xh = toFlat(xq)
  let rounding = 0
  let clipping = 0
  let inside = 0
  for (let i = 0; i < w.length; i++) {
    const e = ((xh[i] ?? 0) - (w[i] ?? 0)) ** 2
    if (Math.abs(w[i] ?? 0) > c) clipping += e
    else {
      rounding += e
      inside++
    }
  }
  const { mse, sqnr } = quantisationError(x, xq)
  return {
    s: qp.scale[0] ?? 0,
    qmax: qp.qmax,
    rounding: rounding / Math.max(inside, 1),
    clipping: clipping / w.length,
    total: mse,
    sqnr,
  }
}

/** The range on a grid from lo to hi that minimises the total MSE. */
export function bestClip(w: Float64Array, bits: number, lo: number, hi: number, step: number): number {
  let best = lo
  let bestMse = Infinity
  for (let c = lo; c <= hi + 1e-9; c += step) {
    const { total } = clippingError(w, bits, c)
    if (total < bestMse) {
      bestMse = total
      best = c
    }
  }
  return best
}
