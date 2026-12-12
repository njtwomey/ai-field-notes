/**
 * Helpers shared by the explanation-by-rules figures: two-moons rows (omai `moons`), a prediction grid over the plot,
 * the boxes of a fitted tree's leaves (omai `nodeRegions`), conversions between boxes and omai rule literals, the
 * edges of a box as one curve, and rule text.
 */
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { argmaxOf, type Literal } from 'omai-engine/rules'
import { toFlat } from 'omai-engine/tensor'
import { type FittedTree, isLeaf, nodeRegions } from 'omai-engine/trees'

export type Range = [number, number]

/** The plotting window of the two-moons figures. */
export const MOONS_X: Range = [-1.6, 2.6]
export const MOONS_Y: Range = [-1.1, 1.6]

/** Rows of two features and their class labels. */
export type Rows = { x: number[][]; y: number[] }

/**
 * A box rule: `lower[j] < x[j] ≤ upper[j]` for every feature j (either end may be infinite), the class it predicts and
 * the share of rows it covers.
 */
export type BoxRule = { lower: number[]; upper: number[]; label: number; cover: number }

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

/** The leaves of a fitted classification tree as box rules (omai `nodeRegions`), with their majority class. */
export function leafBoxes(tree: FittedTree): BoxRule[] {
  const total = tree.nSamples[0] || 1
  return nodeRegions(tree)
    .filter((r) => r !== undefined && isLeaf(tree, r.node))
    .map((r) => ({
      lower: [...r.lower],
      upper: [...r.upper],
      label: tree.classes[argmaxOf(tree.value[r.node])],
      cover: tree.nSamples[r.node] / total,
    }))
}

/** The omai literals of a box (a finite lower end is `>`, a finite upper end `<=`). */
export function boxLiterals(box: Pick<BoxRule, 'lower' | 'upper'>): Literal[] {
  const out: Literal[] = []
  box.lower.forEach((v, j) => {
    if (Number.isFinite(v)) out.push({ feature: j, op: '>', value: v })
  })
  box.upper.forEach((v, j) => {
    if (Number.isFinite(v)) out.push({ feature: j, op: '<=', value: v })
  })
  return out
}

/** The box of a conjunction of threshold literals over `d` features (bounds on one feature intersected). */
export function literalsBox(literals: readonly Literal[], d: number): { lower: number[]; upper: number[] } {
  const lower = new Array<number>(d).fill(Number.NEGATIVE_INFINITY)
  const upper = new Array<number>(d).fill(Number.POSITIVE_INFINITY)
  for (const l of literals) {
    if (l.op === '>') lower[l.feature] = Math.max(lower[l.feature], l.value)
    else if (l.op === '<=') upper[l.feature] = Math.min(upper[l.feature], l.value)
  }
  return { lower, upper }
}

/** A segment between two points. */
export type Segment = { from: [number, number]; to: [number, number] }

/** The four edges of the part of a box on features 0 and 1 inside the window (none when it misses the window). */
export function boxSegments(box: Pick<BoxRule, 'lower' | 'upper'>, xr: Range, yr: Range): Segment[] {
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

/** Segments as one curve, each segment ended by a NaN break. */
export function segmentCurve(segs: readonly Segment[]): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  for (const s of segs) {
    x.push(s.from[0], s.to[0], Number.NaN)
    y.push(s.from[1], s.to[1], Number.NaN)
  }
  return { x, y }
}

/** The centre of the part of a box inside the window, where its label is drawn. */
export function boxCentre(box: Pick<BoxRule, 'lower' | 'upper'>, xr: Range, yr: Range): [number, number] {
  const x0 = Math.max(xr[0], box.lower[0])
  const x1 = Math.min(xr[1], box.upper[0])
  const y0 = Math.max(yr[0], box.lower[1])
  const y1 = Math.min(yr[1], box.upper[1])
  return [(x0 + x1) / 2, (y0 + y1) / 2]
}

const SUB_DIGITS = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉']

/** A box as text, `x₁ ≤ 0.53 ∧ x₂ > 0.20` (`true` for the whole space). */
export function boxText(box: Pick<BoxRule, 'lower' | 'upper'>, digits = 2): string {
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
