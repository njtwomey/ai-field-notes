/**
 * Samples of the engine's Swiss roll (sklearn's make_swiss_roll) with their intrinsic coordinates, for the
 * manifold-learning figures.
 */
import { generate } from 'omai-engine/data'
import { swissRoll } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { asTensor, type TensorLike, toArray } from 'omai-engine/tensor'

/** Arc length of the spiral (t cos t, t sin t) from t = 0: (t sqrt(1 + t^2) + asinh t) / 2. */
export const spiralArc = (t: number): number => 0.5 * (t * Math.sqrt(1 + t * t) + Math.asinh(t))

/**
 * n points of the Swiss roll: t uniform on [1.5 pi, 4.5 pi] along the spiral, height uniform on [0, 21], Gaussian noise
 * of standard deviation `noise` on every coordinate. With `dimension: 2` the rows are the spiral seen end on, (t cos t,
 * t sin t). `arc` is each point's arc length from the start of the roll, the coordinate an unrolling recovers.
 */
export function swissRollSample(
  n: number,
  { noise = 0.2, seed = 1, dimension = 3 }: { noise?: number; seed?: number; dimension?: 2 | 3 } = {},
): { x: number[][]; t: number[]; height: number[]; arc: number[] } {
  const g = generate(swissRoll, { knobs: { n, noise, dimension }, key: keyFromPath(0, seed) })
  const x = toArray(g.data.x) as number[][]
  const latents = toArray(asTensor(g.truth.latents?.['coordinates'] as TensorLike)) as number[][]
  const t = latents.map((r) => r[0])
  const start = spiralArc(1.5 * Math.PI)
  return { x, t, height: latents.map((r) => r[1]), arc: t.map((v) => spiralArc(v) - start) }
}
