/**
 * Points along a circular arc, sampled evenly, at random or more densely at one end, for the locally linear embedding
 * figure. The arc has radius 2 and runs from angle 0.1 pi to 1.4 pi, so it is 2.6 pi = 8.17 long.
 */
import { keyFromPath, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export type Sampling = 'even' | 'random' | 'denser'

/** n points of the arc and their arc length from its start. */
export function arcSample(n: number, sampling: Sampling, seed: number): { x: number[][]; arc: number[] } {
  const grid = Array.from({ length: n }, (_, i) => i / (n - 1))
  const u =
    sampling === 'random'
      ? toFlat(uniform(keyFromPath(0, seed), [n])).sort((a, b) => a - b)
      : sampling === 'denser'
        ? grid.map((v) => v ** 3)
        : grid
  const theta = u.map((v) => Math.PI * (0.1 + 1.3 * v))
  return {
    x: theta.map((a) => [2 * Math.cos(a), 2 * Math.sin(a)]),
    arc: theta.map((a) => 2 * (a - 0.1 * Math.PI)),
  }
}
