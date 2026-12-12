/**
 * Circular-harmonic filters on a pixel grid for the steerable-networks figure: the basis and the steering rule come
 * from omai-engine (`circularHarmonicBasis`, `steerCoefficients`); this module turns them into pixel grids, builds a
 * filter from its coefficients, and draws the oriented test patches the figure correlates them with. Coefficients are
 * in the engine's basis order: [order 0, cos 1, sin 1, cos 2, sin 2, ...].
 */

import { circularHarmonicBasis, steerCoefficients } from 'omai-engine/numerics/geometry'
import { matmul, toArray, toFlat } from 'omai-engine/tensor'

/** One basis filter as a pixel grid, rows bottom first (row 0 is y = -h). */
export interface BasisFilter {
  readonly order: number
  readonly part: 'cos' | 'sin'
  readonly filter: number[][]
}

/** The grid: `size` pixels a side, centred on the middle pixel, x to the right and y up. */
export function gridPoints(size: number): { x: number; y: number }[][] {
  const h = (size - 1) / 2
  return Array.from({ length: size }, (_, iy) => Array.from({ length: size }, (_, ix) => ({ x: ix - h, y: iy - h })))
}

/**
 * The 2 maxOrder + 1 basis filters R_m(r) cos(m phi) and R_m(r) sin(m phi) with R_m(r) = (r / sigma)^m exp(-r^2 / (2
 * sigma^2)), from the engine, as pixel grids.
 */
export function basisGrids(size: number, maxOrder: number, sigma: number): BasisFilter[] {
  return circularHarmonicBasis(size, maxOrder, { sigma }).map((b) => ({
    order: b.order,
    part: b.part,
    filter: toArray(b.filter) as number[][],
  }))
}

/** The filter with the given coefficients: the weighted sum of the basis filters. */
export function filterOf(coefficients: readonly number[], basis: readonly BasisFilter[]): number[][] {
  const first = basis[0].filter
  return first.map((row, i) => row.map((_, j) => basis.reduce((s, b, k) => s + coefficients[k] * b.filter[i][j], 0)))
}

/** The coefficients of the filter turned anticlockwise by theta (the engine's `steerCoefficients`). */
export function steer(coefficients: readonly number[], theta: number): number[] {
  return Array.from(toFlat(steerCoefficients([...coefficients], theta)))
}

/** The sum of the elementwise product of two grids: the correlation at the centre. */
export function correlate(a: readonly (readonly number[])[], b: readonly (readonly number[])[]): number {
  let s = 0
  for (let i = 0; i < a.length; i++) for (let j = 0; j < a[i].length; j++) s += a[i][j] * b[i][j]
  return s
}

/**
 * The response of a patch to the filter turned by each angle, from the patch's 2M + 1 correlations with the basis
 * filters: r(theta) = sum_k steer(c, theta)_k R_k, a trigonometric polynomial of degree M in theta. One batched
 * `steerCoefficients` call over all the angles (the coefficients repeated per angle: the engine does not broadcast
 * order 0 of a single coefficient vector against an array of angles).
 */
export function steeredResponses(
  coefficients: readonly number[],
  basisResponses: readonly number[],
  thetas: readonly number[],
): number[] {
  const steered = steerCoefficients(
    thetas.map(() => [...coefficients]),
    [...thetas],
  )
  return Array.from(
    toFlat(
      matmul(
        steered,
        [...basisResponses].map((v) => [v]),
      ),
    ),
  )
}

/** The kinds of oriented test patch. */
export type PatchKind = 'edge' | 'bar' | 'corner'

/**
 * An oriented test patch sampled on the grid (rows bottom first), with its normal at angle alpha: a smooth step
 * across a line through the centre (edge), a bright line through the centre (bar), or the quadrant between the
 * normal and the normal turned by 90 degrees (corner).
 */
export function orientedPatch(kind: PatchKind, alpha: number, size: number): number[][] {
  const [c, s] = [Math.cos(alpha), Math.sin(alpha)]
  const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))
  return gridPoints(size).map((row) =>
    row.map(({ x, y }) => {
      const u = c * x + s * y
      const v = -s * x + c * y
      if (kind === 'edge') return Math.tanh(u)
      if (kind === 'bar') return Math.exp(-(u * u) / 2)
      return sigmoid(2 * u) * sigmoid(2 * v)
    }),
  )
}
