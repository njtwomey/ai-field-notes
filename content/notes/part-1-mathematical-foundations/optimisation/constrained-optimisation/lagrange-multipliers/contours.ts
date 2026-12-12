/**
 * A function sampled on a grid, and contour levels at quantiles of its values, for omai-render's contours layer (which
 * traces the level sets).
 */

export type Grid = { xs: number[]; ys: number[]; z: number[][] }

/** Sample f on an nx × ny grid over the ranges. z[j][i] is the value at (xs[i], ys[j]). Non-finite values are skipped. */
export function sampleGrid(
  f: (x: number, y: number) => number,
  xRange: [number, number],
  yRange: [number, number],
  n = 81,
): Grid {
  const xs = Array.from({ length: n }, (_, i) => xRange[0] + ((xRange[1] - xRange[0]) * i) / (n - 1))
  const ys = Array.from({ length: n }, (_, j) => yRange[0] + ((yRange[1] - yRange[0]) * j) / (n - 1))
  return { xs, ys, z: ys.map((y) => xs.map((x) => f(x, y))) }
}

/** Levels at quantiles of the grid's finite values: an even spread of contours for any function. */
export function quantileLevels(grid: Grid, qs = [0.03, 0.1, 0.2, 0.32, 0.45, 0.6, 0.75, 0.9]): number[] {
  const values = grid.z
    .flat()
    .filter(Number.isFinite)
    .sort((a, b) => a - b)
  if (values.length === 0) return []
  return qs.map((q) => values[Math.min(values.length - 1, Math.floor(q * values.length))])
}
