/**
 * The good-representation figure: points in the plane in two classes, a disc (radius up to 1.3) and a ring around it
 * (radius 1.7 to 3), with Gaussian noise on both coordinates. Five representations of the same points are read by a
 * linear probe, a least-squares linear classifier (the engine's `lstsq` on targets of plus and minus one), trained on
 * n labelled points: the raw coordinates, the angle alone, the radius alone, radius and angle together, and a generic
 * quadratic expansion. The learning curves average the probe's test accuracy over repeated draws of the labelled
 * points.
 */
import { lstsq } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export type Point2 = [number, number]
export type RepresentationId = 'raw' | 'angle' | 'radius' | 'polar' | 'quadratic'

export const REPRESENTATIONS: { value: RepresentationId; label: string }[] = [
  { value: 'raw', label: 'raw (x₁, x₂)' },
  { value: 'angle', label: 'angle only' },
  { value: 'radius', label: 'radius only' },
  { value: 'polar', label: 'radius and angle' },
  { value: 'quadratic', label: 'quadratic expansion' },
]

/** Labelled-set sizes of the learning curves. */
export const SIZES = [4, 8, 16, 32, 64, 128, 256, 512]
const POOL = 512
const TEST = 1000
const REPEATS = 12
/** Half the side of the square the figure shows. */
export const EXTENT = 3.6

export interface Sample {
  readonly x: Point2[]
  readonly y: number[]
}

/** n points, alternating between the disc (label 0) and the ring (label 1), with noise on both coordinates. */
export function sampleRings(n: number, noise: number, key: readonly number[]): Sample {
  const g = new Generator(keyFromPath(...(key as [number, ...number[]])))
  const u = toFlat(g.uniform([2, n]))
  const z = toFlat(g.normal([2, n]))
  const x: Point2[] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const label = i % 2
    const r = label === 0 ? 1.3 * Math.sqrt(u[i] ?? 0) : 1.7 + 1.3 * (u[i] ?? 0)
    const a = 2 * Math.PI * (u[n + i] ?? 0)
    x.push([r * Math.cos(a) + noise * (z[i] ?? 0), r * Math.sin(a) + noise * (z[n + i] ?? 0)])
    y.push(label)
  }
  return { x, y }
}

/** The features of each point under a representation. */
export function represent(id: RepresentationId, x: readonly Point2[]): number[][] {
  return x.map(([a, b]) => {
    const r = Math.hypot(a, b)
    const c = r > 0 ? a / r : 1
    const s = r > 0 ? b / r : 0
    switch (id) {
      case 'raw':
        return [a, b]
      case 'angle':
        return [c, s]
      case 'radius':
        return [r]
      case 'polar':
        return [r, c, s]
      case 'quadratic':
        return [a, b, a * a, b * b, a * b]
    }
  })
}

/** The least-squares linear probe: weights (bias last) fitted to targets of -1 and +1. */
export function fitProbe(features: readonly number[][], labels: readonly number[]): number[] {
  const design = features.map((f) => [...f, 1])
  return toFlat(
    lstsq(
      design,
      labels.map((l) => [2 * l - 1]),
    ),
  )
}

export function predict(w: readonly number[], features: readonly number[][]): number[] {
  return features.map((f) => (f.reduce((s, v, j) => s + v * (w[j] ?? 0), w[f.length] ?? 0) > 0 ? 1 : 0))
}

const hitRate = (p: readonly number[], y: readonly number[]) =>
  p.reduce((s, v, i) => s + (v === y[i] ? 1 : 0), 0) / y.length

/** The labelled points of one repeat: the first n of a random order of the pool, with both classes present. */
function labelled(repeat: number, n: number, seed: number): number[] {
  const order = toFlat(new Generator(keyFromPath(seed, 52, repeat)).permutation(POOL))
  const take = order.slice(0, n)
  // With very few points, make sure both classes appear: swap in the first point of the missing class.
  const classes = new Set(take.map((i) => i % 2))
  if (classes.size < 2) take[take.length - 1] = order.find((i) => i % 2 !== (take[0] ?? 0) % 2) ?? 0
  return take
}

export interface Curves {
  /** Mean test accuracy at each labelled-set size, by representation. */
  readonly accuracy: Record<RepresentationId, number[]>
  readonly pool: Sample
  readonly test: Sample
}

/** Learning curves of the linear probe on every representation. */
export function learningCurves(noise: number, seed: number): Curves {
  const pool = sampleRings(POOL, noise, [seed, 50])
  const test = sampleRings(TEST, noise, [seed, 51])
  const accuracy = {} as Record<RepresentationId, number[]>
  for (const { value } of REPRESENTATIONS) {
    const poolFeatures = represent(value, pool.x)
    const testFeatures = represent(value, test.x)
    accuracy[value] = SIZES.map((n) => {
      let total = 0
      for (let r = 0; r < REPEATS; r++) {
        const idx = labelled(r, n, seed)
        const w = fitProbe(
          idx.map((i) => poolFeatures[i] ?? []),
          idx.map((i) => pool.y[i] ?? 0),
        )
        total += hitRate(predict(w, testFeatures), test.y)
      }
      return total / REPEATS
    })
  }
  return { accuracy, pool, test }
}

/** The probe fitted on the first repeat's n labelled points, and its predicted class on a grid over the square. */
export function decisionMap(
  id: RepresentationId,
  n: number,
  curves: Curves,
  seed: number,
  grid = 81,
): { values: number[][]; axis: number[]; train: number[] } {
  const train = labelled(0, n, seed)
  const w = fitProbe(
    represent(
      id,
      train.map((i) => curves.pool.x[i] ?? [0, 0]),
    ),
    train.map((i) => curves.pool.y[i] ?? 0),
  )
  const axis = Array.from({ length: grid }, (_, i) => -EXTENT + (2 * EXTENT * i) / (grid - 1))
  const values = axis.map((b) =>
    predict(
      w,
      represent(
        id,
        axis.map((a): Point2 => [a, b]),
      ),
    ),
  )
  return { values, axis, train }
}
