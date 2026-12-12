/**
 * Figure plumbing for the generative semi-supervised notes: an evaluation grid, fields on it, points of a class and a
 * percentage format, and a labelled split of a few points per class.
 */
import { foldIn, type Key, normal, permutation, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** An evaluation grid over a box: the axis values and the points row by row (y outer, x inner). */
export type Grid = { xs: number[]; ys: number[]; points: number[][] }

export function grid(x: readonly [number, number], y: readonly [number, number], nx: number, ny: number): Grid {
  const xs = Array.from({ length: nx }, (_, j) => x[0] + ((x[1] - x[0]) * j) / (nx - 1))
  const ys = Array.from({ length: ny }, (_, i) => y[0] + ((y[1] - y[0]) * i) / (ny - 1))
  return { xs, ys, points: ys.flatMap((b) => xs.map((a) => [a, b])) }
}

/** Heatmap rows of values listed row by row over the grid, through an optional transform. */
export function gridRows(values: ArrayLike<number>, g: Grid, transform: (v: number) => number = (v) => v): number[][] {
  const W = g.xs.length
  return g.ys.map((_, i) => g.xs.map((_, j) => transform(values[i * W + j])))
}

/** Heatmap rows of P(class 1) − ½ from row-major two-class probabilities on a grid. */
export function centredField(probs: ArrayLike<number>, g: Grid): number[][] {
  const W = g.xs.length
  return g.ys.map((_, i) => g.xs.map((_, j) => probs[2 * (i * W + j) + 1] - 0.5))
}

/** Points of the rows whose class is `c`, as x and y arrays for one points layer. */
export function pointsOf(rows: readonly (readonly number[])[], cls: ArrayLike<number>, c: number) {
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i < cls.length; i++)
    if (cls[i] === c) {
      x.push(rows[i][0])
      y.push(rows[i][1])
    }
  return { x, y }
}

/** A percentage with no decimals, or an ellipsis while a value is pending. */
export const percent = (v: number | undefined) =>
  v === undefined || !Number.isFinite(v) ? '…' : `${Math.round(100 * v)}%`

/**
 * A labelled set of `perClass` points of each class chosen at random: the label of every point (−1 unlabelled), the
 * labelled and the unlabelled points in increasing order.
 */
export function labelPerClass(y: readonly number[], perClass: number, key: Key) {
  const classes = [...new Set(y)].sort((p, q) => p - q)
  const labelled = classes
    .flatMap((c, k) => {
      const members = y.flatMap((v, i) => (v === c ? [i] : []))
      return toFlat(permutation(foldIn(key, k), members.length))
        .slice(0, perClass)
        .map((j) => members[j])
    })
    .sort((p, q) => p - q)
  const chosen = new Set(labelled)
  return {
    labels: y.map((v, i) => (chosen.has(i) ? v : -1)),
    labelled,
    unlabelled: y.map((_, i) => i).filter((i) => !chosen.has(i)),
  }
}

/**
 * Two classes on parallel sine waves (the M2 figure's data): a shared style t uniform on [−2, 2] sets the position
 * along the wave, the class c (alternating 0 and 1) the offset, x = (t, (2c − 1) o + a sin(f t)) plus Gaussian noise.
 */
export function parallelWaves(
  key: Key,
  options: { n?: number; offset?: number; amplitude?: number; frequency?: number; noise?: number } = {},
) {
  const { n = 200, offset: o = 0.5, amplitude: a = 0.6, frequency: f = 1.6, noise: sd = 0.08 } = options
  const t = toFlat(uniform(foldIn(key, 0), [n], { low: -2, high: 2 }))
  const e = sd > 0 ? toFlat(normal(foldIn(key, 1), [n, 2], { scale: sd })) : new Array<number>(2 * n).fill(0)
  const y = Array.from({ length: n }, (_, i) => i % 2)
  const rows = y.map((c, i) => [t[i] + e[2 * i], (2 * c - 1) * o + a * Math.sin(f * t[i]) + e[2 * i + 1]])
  return { rows, y, style: t }
}

/**
 * Rectangles of a categorical field on a grid, one per run of equal codes along each row of cells (cell edges halfway
 * between grid values), as `polygons` items named by code so the legend lists each category once.
 */
export function cellShapes(
  codes: readonly number[],
  g: Grid,
  styles: Readonly<Record<number, { name: string; colour: string; opacity?: number }>>,
) {
  const W = g.xs.length
  const edge = (v: readonly number[], i: number) =>
    i <= 0
      ? v[0] - (v[1] - v[0]) / 2
      : i >= v.length
        ? v[v.length - 1] + (v[v.length - 1] - v[v.length - 2]) / 2
        : (v[i - 1] + v[i]) / 2
  const out: { name: string; colour: string; opacity: number; edges: false; points: [number, number][] }[] = []
  g.ys.forEach((_, r) => {
    let j = 0
    while (j < W) {
      const c = codes[r * W + j]
      let k = j
      while (k + 1 < W && codes[r * W + k + 1] === c) k++
      const style = styles[c]
      if (style) {
        const [x0, x1, y0, y1] = [edge(g.xs, j), edge(g.xs, k + 1), edge(g.ys, r), edge(g.ys, r + 1)]
        out.push({
          name: style.name,
          colour: style.colour,
          opacity: style.opacity ?? 0.35,
          edges: false,
          points: [
            [x0, y0],
            [x1, y0],
            [x1, y1],
            [x0, y1],
          ],
        })
      }
      j = k + 1
    }
  })
  return out
}
