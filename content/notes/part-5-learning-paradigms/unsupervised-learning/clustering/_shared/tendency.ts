/**
 * Uniform reference data over the bounding box of a sample, the null of the clustering-tendency figures (the Hopkins
 * statistic itself is the engine's `hopkinsStatistic`). Randomness comes in as a `uniform` function so the caller seeds
 * it from an omai `Generator`.
 */

export type Rows = number[][]
type Uniform = () => number

/** Per-column minimum and maximum. */
export function boundingBox(x: Rows): { lo: number[]; hi: number[] } {
  const d = x[0].length
  const lo = Array.from({ length: d }, (_, c) => Math.min(...x.map((r) => r[c])))
  const hi = Array.from({ length: d }, (_, c) => Math.max(...x.map((r) => r[c])))
  return { lo, hi }
}

/** `n` points drawn uniformly from a box. */
export function uniformInBox(n: number, box: { lo: number[]; hi: number[] }, u: Uniform): Rows {
  return Array.from({ length: n }, () => box.lo.map((l, c) => l + (box.hi[c] - l) * u()))
}
