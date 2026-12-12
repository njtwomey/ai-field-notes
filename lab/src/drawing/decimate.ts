/**
 * Decimation of long lines for drawing (presentation code, kept in the lab): largest-triangle-three-buckets and min-max
 * decimation. Neither omai-render nor omai-engine has a line decimator yet (logged as a gap); the results are omai
 * tensors.
 */

import { fromStorage, isTensor, type Tensor, toFlat } from 'omai-engine/tensor'

const axis = (v: Tensor | ArrayLike<number>): number[] => (isTensor(v) ? toFlat(v) : Array.from(v))

/** A decimated line: the kept points and their indices in the original. */
export interface Decimated {
  x: Tensor
  y: Tensor
  /** Indices of the kept points, ascending; int32. */
  index: Tensor
}

const kept = (xs: readonly number[], ys: readonly number[], keep: readonly number[]): Decimated => ({
  x: fromStorage(
    Float64Array.from(keep, (i) => xs[i] ?? Number.NaN),
    [keep.length],
    'float64',
  ),
  y: fromStorage(
    Float64Array.from(keep, (i) => ys[i] ?? Number.NaN),
    [keep.length],
    'float64',
  ),
  index: fromStorage(Int32Array.from(keep), [keep.length], 'int32'),
})

/**
 * Largest-triangle-three-buckets downsampling (Steinarsson, 2013, "Downsampling time series for visual
 * representation", MSc thesis, University of Iceland, §4.2): keeps the first and last points and, from each of
 * `threshold − 2` buckets, the point forming the largest triangle with the previously kept point and the next
 * bucket's mean. Preserves the visual shape of a line far better than taking every k-th point. x must be ascending.
 */
export function lttb(x: Tensor | ArrayLike<number>, y: Tensor | ArrayLike<number>, threshold: number): Decimated {
  const xs = axis(x)
  const ys = axis(y)
  const n = xs.length
  if (ys.length !== n) throw new Error('lttb: x and y must have the same length')
  const at = (v: readonly number[], i: number): number => v[i] ?? Number.NaN
  const keep: number[] = []
  if (threshold >= n || threshold < 3) for (let i = 0; i < n; i++) keep.push(i)
  else {
    const every = (n - 2) / (threshold - 2)
    let a = 0
    keep.push(0)
    for (let b = 0; b < threshold - 2; b++) {
      // The next bucket's average is the third vertex of the triangle.
      const nextStart = Math.floor((b + 1) * every) + 1
      const nextEnd = Math.min(Math.floor((b + 2) * every) + 1, n)
      let ax = 0
      let ay = 0
      for (let i = nextStart; i < nextEnd; i++) {
        ax += at(xs, i)
        ay += at(ys, i)
      }
      const m = nextEnd - nextStart
      ax /= m
      ay /= m
      const start = Math.floor(b * every) + 1
      const end = Math.floor((b + 1) * every) + 1
      let best = start
      let bestArea = -1
      for (let i = start; i < end; i++) {
        const area = Math.abs((at(xs, a) - ax) * (at(ys, i) - at(ys, a)) - (at(xs, a) - at(xs, i)) * (ay - at(ys, a)))
        if (area > bestArea) {
          bestArea = area
          best = i
        }
      }
      keep.push(best)
      a = best
    }
    keep.push(n - 1)
  }
  return kept(xs, ys, keep)
}

/**
 * Min–max decimation: split the line into `buckets` equal index ranges and keep each range's minimum and maximum (in
 * index order), plus the first and last points. Every extreme survives, so spikes are never lost; the result has at
 * most 2·buckets + 2 points.
 */
export function minMaxDecimate(
  x: Tensor | ArrayLike<number>,
  y: Tensor | ArrayLike<number>,
  buckets: number,
): Decimated {
  const xs = axis(x)
  const ys = axis(y)
  const n = xs.length
  const v = (i: number): number => ys[i] ?? Number.NaN
  const keep = new Set<number>([0, n - 1])
  if (2 * buckets + 2 >= n) for (let i = 0; i < n; i++) keep.add(i)
  else
    for (let b = 0; b < buckets; b++) {
      const start = Math.floor((b * n) / buckets)
      const end = Math.floor(((b + 1) * n) / buckets)
      let lo = start
      let hi = start
      for (let i = start; i < end; i++) {
        if (v(i) < v(lo)) lo = i
        if (v(i) > v(hi)) hi = i
      }
      keep.add(lo)
      keep.add(hi)
    }
  const index = [...keep].filter((i) => i >= 0 && i < n).sort((a, b) => a - b)
  return kept(xs, ys, index)
}
