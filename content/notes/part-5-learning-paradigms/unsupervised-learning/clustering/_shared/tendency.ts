/**
 * Clustering tendency: the Hopkins statistic, and the uniform reference data it compares with. `hopkins` stands in
 * for a missing omai-engine function (`hopkinsStatistic`, sketched in OMAI_ENGINE_GAPS.md under clustering-5); it is
 * composed from omai's brute-force nearest-neighbour search. Randomness comes in as a `uniform` function so the
 * caller seeds it from an omai `Generator`.
 */
import { kNearest } from 'omai-engine/numerics/spatial'
import { toArray } from 'omai-engine/tensor'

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

/**
 * Hopkins statistic H = Σ uᵢᵈ / (Σ uᵢᵈ + Σ wᵢᵈ), averaged over `reps` draws. uᵢ is the distance from a uniform point in
 * the bounding box to the nearest data point, wᵢ the distance from a sampled data point to its nearest other data
 * point, with m of each. Under uniform data H follows Beta(m, m), centred on 0.5; clustered data push it towards 1.
 */
export function hopkins(x: Rows, m: number, reps: number, u: Uniform): number {
  const n = x.length
  const d = x[0].length
  const box = boundingBox(x)
  let total = 0
  for (let r = 0; r < reps; r++) {
    const picked = new Set<number>()
    while (picked.size < Math.min(m, n)) picked.add(Math.floor(u() * n))
    const sampled = [...picked].map((i) => x[i])
    // The nearest neighbour of a sampled data point is itself; its nearest other point is the second.
    const w = (toArray(kNearest(x, sampled, 2).distances) as number[][]).map((row) => row[1])
    const uniform = uniformInBox(picked.size, box, u)
    const near = (toArray(kNearest(x, uniform, 1).distances) as number[][]).map((row) => row[0])
    const sw = w.reduce((s, v) => s + v ** d, 0)
    const su = near.reduce((s, v) => s + v ** d, 0)
    total += su / (su + sw)
  }
  return total / reps
}
