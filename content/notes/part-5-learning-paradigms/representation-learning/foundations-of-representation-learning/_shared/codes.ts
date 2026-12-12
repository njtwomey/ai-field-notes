/**
 * The distributed-representation figure: n binary features of a point in the square [-1, 1]^2, each the side of a line
 * the point falls on (a distributed code, one bit per feature), against n prototypes, each point coded by its nearest
 * prototype as a one-hot vector (a local code; the engine's `kNearest`). Both maps are evaluated on a grid, which also
 * counts the regions each code tells apart and places a label at each region's centre.
 */
import { kNearest } from 'omai-engine/numerics/spatial'
import { toFlat } from 'omai-engine/tensor'

export type Point2 = [number, number]

/** Grid points per side of the square. */
export const GRID = 121
/** The grid coordinates along each axis, from -1 to 1. */
export const AXIS = Array.from({ length: GRID }, (_, i) => -1 + (2 * i) / (GRID - 1))

/** The most regions n lines in general position cut the plane into: 1 + n + n(n - 1)/2. */
export function maxRegions(n: number, dimension = 2): number {
  let total = 0
  let choose = 1
  for (let i = 0; i <= Math.min(dimension, n); i++) {
    total += choose
    choose = (choose * (n - i)) / (i + 1)
  }
  return total
}

/** Default lines: directions spread over half a turn, irregular offsets, each as two endpoints inside the square. */
export function defaultLines(n: number): Point2[] {
  return Array.from({ length: n }, (_, i) => {
    const a = (Math.PI * i) / n + 0.2
    const d: Point2 = [Math.cos(a), Math.sin(a)]
    const o = 0.3 * Math.sin(2.1 * i + 0.5)
    const p: Point2 = [-o * d[1], o * d[0]]
    return [
      [p[0] - 0.65 * d[0], p[1] - 0.65 * d[1]],
      [p[0] + 0.65 * d[0], p[1] + 0.65 * d[1]],
    ] as Point2[]
  }).flat()
}

/** Default prototypes: n points on a circle of radius 0.55. */
export function defaultPrototypes(n: number): Point2[] {
  if (n === 1) return [[0, 0]]
  return Array.from({ length: n }, (_, i) => {
    const a = (2 * Math.PI * i) / n + 0.3
    return [0.55 * Math.cos(a), 0.55 * Math.sin(a)] as Point2
  })
}

/** The segment of the line through p and q that lies inside the square, or undefined when p = q. */
export function clipToSquare(p: Point2, q: Point2): [Point2, Point2] | undefined {
  const d: Point2 = [q[0] - p[0], q[1] - p[1]]
  if (Math.hypot(d[0], d[1]) < 1e-9) return undefined
  let lo = -Infinity
  let hi = Infinity
  for (const j of [0, 1] as const) {
    if (Math.abs(d[j]) < 1e-12) {
      if (Math.abs(p[j]) > 1) return undefined
      continue
    }
    const a = (-1 - p[j]) / d[j]
    const b = (1 - p[j]) / d[j]
    lo = Math.max(lo, Math.min(a, b))
    hi = Math.min(hi, Math.max(a, b))
  }
  if (lo > hi) return undefined
  return [
    [p[0] + lo * d[0], p[1] + lo * d[1]],
    [p[0] + hi * d[0], p[1] + hi * d[1]],
  ]
}

export interface CodeMap {
  /** values[row][col] for the heatmap, row 0 at the bottom (y = -1). */
  readonly values: number[][]
  /** One label per region: its code, at the centre of its grid cells. */
  readonly labels: { x: number; y: number; text: string }[]
  /** The number of regions with at least one grid point. */
  readonly regions: number
}

function collect(codeOf: (row: number, col: number) => string, valueOf: (code: string) => number): CodeMap {
  const sums = new Map<string, { x: number; y: number; count: number }>()
  const values = AXIS.map((y, row) =>
    AXIS.map((x, col) => {
      const code = codeOf(row, col)
      const s = sums.get(code) ?? { x: 0, y: 0, count: 0 }
      s.x += x
      s.y += y
      s.count += 1
      sums.set(code, s)
      return valueOf(code)
    }),
  )
  const labels = [...sums.entries()].map(([text, s]) => ({ x: s.x / s.count, y: s.y / s.count, text }))
  return { values, labels, regions: sums.size }
}

/**
 * The distributed code: bit i is 1 when the point lies to the left of line i, drawn from its first endpoint to its
 * second. The heatmap value is the number of 1 bits, so that neighbouring regions always differ in colour.
 */
export function distributedMap(ends: readonly Point2[]): CodeMap {
  const n = Math.floor(ends.length / 2)
  return collect(
    (row, col) => {
      const x = AXIS[col] ?? 0
      const y = AXIS[row] ?? 0
      let code = ''
      for (let i = 0; i < n; i++) {
        const [p, q] = [ends[2 * i] ?? [0, 0], ends[2 * i + 1] ?? [1, 0]]
        const side = (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])
        code += side > 0 ? '1' : '0'
      }
      return code
    },
    (code) => [...code].filter((c) => c === '1').length,
  )
}

/** The local code: the one-hot vector of the nearest prototype. The heatmap value is the prototype's index. */
export function localMap(prototypes: readonly Point2[]): CodeMap {
  const n = prototypes.length
  const queries = AXIS.flatMap((y) => AXIS.map((x) => [x, y]))
  const nearest = toFlat(kNearest(prototypes as Point2[], queries, 1).indices)
  return collect(
    (row, col) => {
      const k = nearest[row * GRID + col] ?? 0
      return Array.from({ length: n }, (_, i) => (i === k ? '1' : '0')).join('')
    },
    (code) => code.indexOf('1'),
  )
}
