/**
 * Seeded toy data sets for the unsupervised-learning widgets, drawn by omai-engine's generators (`makeBlobs`, and
 * `moons` and `circles` at uniform random angles or evenly spaced as scikit-learn places them), as plane points with
 * their group labels.
 */
import { generate } from 'omai-engine/data'
import { circles, makeBlobs, moons as moonsGenerator } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { type Tensor, toArray, toFlat } from 'omai-engine/tensor'

export type Point = [number, number]

type Labelled = { points: Point[]; labels: number[] }

const labelled = (x: Tensor, y: Tensor): Labelled => ({
  points: (toArray(x) as number[][]).map((r): Point => [r[0] ?? 0, r[1] ?? 0]),
  labels: Array.from(toFlat(y)),
})

/** Isotropic Gaussian blobs: `sizes[j]` points around `centres[j]` with standard deviation `sd[j]`, grouped by blob. */
export function blobs(centres: Point[], sizes: number[], sd: number[], seed: number): Labelled {
  const g = makeBlobs(keyFromPath(0, seed), {
    centers: centres.map((c) => [...c]),
    counts: sizes,
    sd,
    shuffle: false,
  })
  return labelled(g.data.x, g.data.y)
}

/** Two interleaved half circles at uniform random angles (upper moon first), the usual test that convex clustering fails. */
export function moons(n: number, noise: number, seed: number): Labelled {
  const g = generate(moonsGenerator, {
    knobs: { n, noise, spacing: 'random', shuffle: false },
    key: keyFromPath(0, seed),
  })
  return labelled(g.data.x, g.data.y)
}

/** Two concentric rings of radius 1 (first) and `inner`, at evenly spaced angles, with Gaussian noise. */
export function rings(n: number, inner: number, noise: number, seed: number): Labelled {
  const g = generate(circles, { knobs: { n, noise, factor: inner, shuffle: false }, key: keyFromPath(0, seed) })
  return labelled(g.data.x, g.data.y)
}
