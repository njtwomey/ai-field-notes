/**
 * Helpers shared by the explanation-by-rules figures: two-moons rows (omai `moons`), a prediction grid over the plot,
 * the edges of a box (omai `RuleBox`, from `leafBoxes` or `literalsBox`) as segments, and rule text.
 */
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import type { RuleBox } from 'omai-engine/rules'
import { toFlat } from 'omai-engine/tensor'

export type Range = [number, number]

/** The plotting window of the two-moons figures. */
export const MOONS_X: Range = [-1.6, 2.6]
export const MOONS_Y: Range = [-1.1, 1.6]

/** Rows of two features and their class labels. */
export type Rows = { x: number[][]; y: number[] }

/** Two moons (omai `moons`) as plain rows, keyed by the seed and a part number (training, test, sample). */
export function moonRows(seed: number, part: number, n: number, noise: number): Rows {
  const d = generate(moons, { knobs: { n, noise }, key: keyFromPath(seed, 'moons', part) }).data
  const f = toFlat(d.x)
  const y = Array.from(toFlat(d.y), Number)
  return { x: y.map((_, i) => [f[2 * i], f[2 * i + 1]]), y }
}

/** Cell centres of a prediction grid over the window and its points as rows (row-major, y outer). */
export function predictionGrid(xr: Range, yr: Range, nx: number, ny: number) {
  const gx = Array.from({ length: nx }, (_, i) => xr[0] + ((xr[1] - xr[0]) * i) / (nx - 1))
  const gy = Array.from({ length: ny }, (_, j) => yr[0] + ((yr[1] - yr[0]) * j) / (ny - 1))
  const rows = gy.flatMap((y) => gx.map((x) => [x, y]))
  return { gx, gy, rows }
}

/** Values on a grid's rows as heatmap rows (row 0 at the bottom). */
export function asGrid(values: ArrayLike<number>, nx: number, ny: number): number[][] {
  return Array.from({ length: ny }, (_, r) => Array.from({ length: nx }, (_, c) => values[r * nx + c]))
}

/** The rows as one row-major array, the layout omai `coverageOf` and `predictCounts` read. */
export function flatRows(rows: readonly (readonly number[])[]): Float64Array {
  const d = rows.length > 0 ? rows[0].length : 0
  const out = new Float64Array(rows.length * d)
  rows.forEach((r, i) => {
    for (let j = 0; j < d; j++) out[i * d + j] = r[j]
  })
  return out
}

/** A segment between two points. */
export type Segment = { from: [number, number]; to: [number, number] }

/** The four edges of the part of a box on features 0 and 1 inside the window (none when it misses the window). */
export function boxSegments(box: RuleBox, xr: Range, yr: Range): Segment[] {
  const x0 = Math.max(xr[0], box.lower[0])
  const x1 = Math.min(xr[1], box.upper[0])
  const y0 = Math.max(yr[0], box.lower[1])
  const y1 = Math.min(yr[1], box.upper[1])
  if (!(x0 < x1 && y0 < y1)) return []
  const c: [number, number][] = [
    [x0, y0],
    [x1, y0],
    [x1, y1],
    [x0, y1],
  ]
  return c.map((from, k) => ({ from, to: c[(k + 1) % 4] }))
}

/** The centre of the part of a box inside the window, where its label is drawn. */
export function boxCentre(box: RuleBox, xr: Range, yr: Range): [number, number] {
  const x0 = Math.max(xr[0], box.lower[0])
  const x1 = Math.min(xr[1], box.upper[0])
  const y0 = Math.max(yr[0], box.lower[1])
  const y1 = Math.min(yr[1], box.upper[1])
  return [(x0 + x1) / 2, (y0 + y1) / 2]
}

const SUB_DIGITS = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉']

/** A box as text, `x₁ ≤ 0.53 ∧ x₂ > 0.20` (`true` for the whole space). */
export function boxText(box: RuleBox, digits = 2): string {
  const parts: string[] = []
  box.lower.forEach((lo, j) => {
    const hi = box.upper[j]
    const name = `x${SUB_DIGITS[j + 1] ?? j + 1}`
    const f = (v: number) => v.toFixed(digits)
    if (Number.isFinite(lo) && Number.isFinite(hi)) parts.push(`${f(lo)} < ${name} ≤ ${f(hi)}`)
    else if (Number.isFinite(lo)) parts.push(`${name} > ${f(lo)}`)
    else if (Number.isFinite(hi)) parts.push(`${name} ≤ ${f(hi)}`)
  })
  return parts.length === 0 ? 'true' : parts.join(' ∧ ')
}
