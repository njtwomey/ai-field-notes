/**
 * Synthetic sets and point clouds for the geometric-deep-learning figures, composed from omai-engine's keyed uniform
 * draws (omai-engine has no set-regression or outline-cloud generator yet, gap DS-13).
 */
import { foldIn, type Key, randint, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** What a set-regression target is: the sum, the maximum or the population variance of the set. */
export type SetTarget = 'sum' | 'max' | 'variance'

/** Sets of numbers and their targets. */
export interface NumberSets {
  sets: number[][]
  targets: Record<SetTarget, number[]>
}

/**
 * Sets of numbers uniform on [0, high], each of a size uniform on the integers minSize..maxSize, with their sums,
 * maxima and population variances.
 *
 * @param key The key of the draws.
 * @param options The number of sets, the size range and the upper end of the numbers (default 1).
 * @returns The sets and the three targets.
 */
export function numberSets(
  key: Key,
  options: { count: number; minSize: number; maxSize: number; high?: number },
): NumberSets {
  const { count, minSize, maxSize, high = 1 } = options
  const sizes = toFlat(randint(foldIn(key, 0), [count], minSize, maxSize + 1))
  const values = toFlat(uniform(foldIn(key, 1), [count, maxSize], { high }))
  const sets = Array.from({ length: count }, (_, b) => values.slice(b * maxSize, b * maxSize + sizes[b]))
  const mean = (v: readonly number[]) => v.reduce((a, b) => a + b, 0) / v.length
  return {
    sets,
    targets: {
      sum: sets.map((v) => v.reduce((a, b) => a + b, 0)),
      max: sets.map((v) => Math.max(...v)),
      variance: sets.map((v) => {
        const m = mean(v)
        return mean(v.map((x) => (x - m) ** 2))
      }),
    },
  }
}

/** The shapes of {@link shapeClouds}, in label order. */
export const CLOUD_SHAPES = ['circle', 'square', 'triangle'] as const

/** The point at fraction t of the way round the outline of a shape of circumradius 1 centred at the origin. */
function outlinePoint(shape: (typeof CLOUD_SHAPES)[number], t: number): [number, number] {
  if (shape === 'circle') return [Math.cos(2 * Math.PI * t), Math.sin(2 * Math.PI * t)]
  const sides = shape === 'square' ? 4 : 3
  const side = Math.min(sides - 1, Math.floor(t * sides))
  const u = t * sides - side
  const corner = (k: number): [number, number] => {
    const a = Math.PI / 2 + (2 * Math.PI * k) / sides + (shape === 'square' ? Math.PI / 4 : 0)
    return [Math.cos(a), Math.sin(a)]
  }
  const [a, b] = [corner(side), corner(side + 1)]
  return [a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])]
}

/**
 * Noisy 2-D point clouds of circles, squares and triangles: `points` points uniformly along the outline, the shape
 * rotated by a uniform angle (unless `rotate` is false), scaled by a factor uniform on [0.8, 1.2], and each point
 * jittered by uniform noise of half-width `noise`. Labels index {@link CLOUD_SHAPES}, cycling so the classes balance.
 *
 * @param key The key of the draws.
 * @param options The number of clouds, the points per cloud, the noise (default 0.05) and whether to rotate.
 * @returns The clouds, each a list of points, and their labels.
 */
export function shapeClouds(
  key: Key,
  options: { count: number; points: number; noise?: number; rotate?: boolean },
): { clouds: [number, number][][]; labels: number[] } {
  const { count, points } = options
  const noise = options.noise ?? 0.05
  const angles = toFlat(uniform(foldIn(key, 0), [count]))
  const scales = toFlat(uniform(foldIn(key, 1), [count], { low: 0.8, high: 1.2 }))
  const where = toFlat(uniform(foldIn(key, 2), [count, points]))
  const jitter = toFlat(uniform(foldIn(key, 3), [count, points, 2], { low: -noise, high: noise }))
  const clouds = Array.from({ length: count }, (_, b) => {
    const shape = CLOUD_SHAPES[b % CLOUD_SHAPES.length]
    const angle = options.rotate === false ? 0 : 2 * Math.PI * angles[b]
    const [c, s] = [Math.cos(angle), Math.sin(angle)]
    return Array.from({ length: points }, (_, k): [number, number] => {
      const [px, py] = outlinePoint(shape, where[b * points + k])
      const i = (b * points + k) * 2
      return [scales[b] * (c * px - s * py) + jitter[i], scales[b] * (s * px + c * py) + jitter[i + 1]]
    })
  })
  return { clouds, labels: clouds.map((_, b) => b % CLOUD_SHAPES.length) }
}
