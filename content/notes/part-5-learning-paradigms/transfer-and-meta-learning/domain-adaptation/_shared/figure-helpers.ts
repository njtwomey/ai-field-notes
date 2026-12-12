/**
 * Figure plumbing for the domain adaptation figures: an evaluation grid, fields and class regions on it, the points of
 * one class, and a percentage format.
 */

/** An evaluation grid over a box: the axis values and the points row by row (y outer, x inner). */
export type Grid = { xs: number[]; ys: number[]; points: number[][] }

export function grid(x: readonly [number, number], y: readonly [number, number], nx: number, ny: number): Grid {
  const xs = Array.from({ length: nx }, (_, j) => x[0] + ((x[1] - x[0]) * j) / (nx - 1))
  const ys = Array.from({ length: ny }, (_, i) => y[0] + ((y[1] - y[0]) * i) / (ny - 1))
  return { xs, ys, points: ys.flatMap((b) => xs.map((a) => [a, b])) }
}

/** Rows (bottom row first) of values listed row by row over the grid, through a transform. */
export function gridRows(values: readonly number[], g: Grid, transform: (v: number, i: number) => number): number[][] {
  const W = g.xs.length
  return g.ys.map((_, i) => g.xs.map((_, j) => transform(values[i * W + j] ?? 0, i * W + j)))
}

/** Points of the rows whose class is `c`, as x and y arrays for one points layer. */
export function pointsOf(rows: readonly (readonly number[])[], cls: readonly number[], c: number) {
  const x: number[] = []
  const y: number[] = []
  cls.forEach((v, i) => {
    if (v === c) {
      x.push(rows[i]?.[0] ?? 0)
      y.push(rows[i]?.[1] ?? 0)
    }
  })
  return { x, y }
}

/** A percentage with no decimals, or an ellipsis while a value is pending. */
export const percent = (v: number | undefined) =>
  v === undefined || !Number.isFinite(v) ? '…' : `${Math.round(100 * v)}%`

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
  const edge = (v: readonly number[], i: number) => {
    const first = v[0] ?? 0
    const last = v[v.length - 1] ?? 0
    if (i <= 0) return first - ((v[1] ?? first) - first) / 2
    if (i >= v.length) return last + (last - (v[v.length - 2] ?? last)) / 2
    return ((v[i - 1] ?? 0) + (v[i] ?? 0)) / 2
  }
  const out: { name: string; colour: string; opacity: number; edges: false; points: [number, number][] }[] = []
  g.ys.forEach((_, r) => {
    let j = 0
    while (j < W) {
      const c = codes[r * W + j] ?? -1
      let k = j
      while (k + 1 < W && codes[r * W + k + 1] === c) k++
      const style = styles[c]
      if (style) {
        const [x0, x1, y0, y1] = [edge(g.xs, j), edge(g.xs, k + 1), edge(g.ys, r), edge(g.ys, r + 1)]
        out.push({
          name: style.name,
          colour: style.colour,
          opacity: style.opacity ?? 0.3,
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
