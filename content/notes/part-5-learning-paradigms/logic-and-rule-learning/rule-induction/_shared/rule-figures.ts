/**
 * Drawing helpers shared by the rule-induction figures: the box a conjunction of thresholds cuts out of a 2-d plot,
 * a prediction grid over the plot, two-moons data as plain rows, and the Titanic table as coded rows.
 */
import { generate } from 'omai-engine/data'
import { moons, titanic } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import type { Literal } from 'omai-engine/rules'
import { toFlat } from 'omai-engine/tensor'

export type Range = [number, number]

/** A test `lower < x[feature] ≤ upper` (either end may be infinite), the shape of aifn's rule predicates. */
export type Interval = { feature: number; lower: number; upper: number }

/** The plotting window used by the two-moons figures. */
export const MOONS_X: Range = [-1.6, 2.6]
export const MOONS_Y: Range = [-1.1, 1.6]

/** The four edges of the box a rule of thresholds on features 0 and 1 cuts out of the window. */
export function boxSegments(
  rule: readonly Interval[],
  xr: Range,
  yr: Range,
): { from: [number, number]; to: [number, number] }[] {
  const b = { x0: xr[0], x1: xr[1], y0: yr[0], y1: yr[1] }
  for (const p of rule) {
    if (p.feature === 0) {
      b.x0 = Math.max(b.x0, p.lower)
      b.x1 = Math.min(b.x1, p.upper)
    } else if (p.feature === 1) {
      b.y0 = Math.max(b.y0, p.lower)
      b.y1 = Math.min(b.y1, p.upper)
    }
  }
  if (b.x0 >= b.x1 || b.y0 >= b.y1) return []
  const c: [number, number][] = [
    [b.x0, b.y0],
    [b.x1, b.y0],
    [b.x1, b.y1],
    [b.x0, b.y1],
  ]
  return c.map((from, k) => ({ from, to: c[(k + 1) % 4] }))
}

/**
 * The threshold literals of an omai rule (`<=` and `>`) as intervals, one per feature (bounds on the same feature
 * intersected), sorted by feature.
 */
export function intervalsOf(literals: readonly Literal[]): Interval[] {
  const by = new Map<number, Interval>()
  for (const l of literals) {
    const q = by.get(l.feature) ?? { feature: l.feature, lower: -Infinity, upper: Infinity }
    if (l.op === '<=') q.upper = Math.min(q.upper, l.value)
    else if (l.op === '>') q.lower = Math.max(q.lower, l.value)
    by.set(l.feature, q)
  }
  return [...by.values()].sort((a, b) => a.feature - b.feature)
}

/** A rule of intervals as text, `x1 ≤ 0.53 ∧ x2 > 0.20` (`true` for the empty rule), as the moons figures print it. */
export function intervalText(rule: readonly Interval[], digits = 2): string {
  if (rule.length === 0) return 'true'
  const f = (v: number) => v.toFixed(digits)
  return rule
    .map((c) => {
      const name = `x${c.feature + 1}`
      if (c.lower === -Infinity) return `${name} ≤ ${f(c.upper)}`
      if (c.upper === Infinity) return `${name} > ${f(c.lower)}`
      return `${f(c.lower)} < ${name} ≤ ${f(c.upper)}`
    })
    .join(' ∧ ')
}

/** Cell centres of a prediction grid over the window, and the grid's points as rows (row-major, y outer). */
export function predictionGrid(xr: Range, yr: Range, nx: number, ny: number) {
  const gx = Array.from({ length: nx }, (_, i) => xr[0] + ((xr[1] - xr[0]) * i) / (nx - 1))
  const gy = Array.from({ length: ny }, (_, j) => yr[0] + ((yr[1] - yr[0]) * j) / (ny - 1))
  const rows = gy.flatMap((y) => gx.map((x) => [x, y]))
  return { gx, gy, rows }
}

/** Values on the grid's rows as the row-major z of a `Raster`. */
export function asGrid(values: ArrayLike<number>, nx: number, ny: number): number[][] {
  return Array.from({ length: ny }, (_, r) => Array.from({ length: nx }, (_, c) => values[r * nx + c]))
}

/** Two moons (omai `moons`, keyed by the seed) as plain rows and labels. */
export function moonRows(seed: number | string, n: number, noise: number) {
  const d = generate(moons, { knobs: { n, noise }, key: keyFromPath(0, seed) }).data
  const f = toFlat(d.x)
  const y = Array.from(toFlat(d.y), Number)
  const rows = y.map((_, i) => [f[2 * i], f[2 * i + 1]])
  return { rows, y, x1: rows.map((r) => r[0]), x2: rows.map((r) => r[1]) }
}

/** Display names of the Titanic features and their levels, in the coding of `titanicRows`. */
export const TITANIC_NAMES = ['class', 'sex', 'age'] as const
export const TITANIC_LEVELS: Readonly<Record<number, readonly string[]>> = {
  0: ['1st', '2nd', '3rd', 'crew'],
  1: ['male', 'female'],
  2: ['child', 'adult'],
}

/**
 * The 2201 people aboard the Titanic (omai `titanic`) as rows of level codes: class (0 1st, 1 2nd, 2 3rd, 3 crew),
 * sex (0 male, 1 female), age (0 child, 1 adult); `y` is 1 for a survivor.
 */
export function titanicRows() {
  const c = titanic().columns
  const codes = (name: string) => {
    const col = c[name]
    if (!col || col.kind !== 'categorical') throw new Error(`titanic has no categorical column ${name}`)
    return toFlat(col.codes)
  }
  // omai codes class as 1st, 2nd, 3rd, Crew, sex as female, male, age as child, adult and survived as no, yes.
  const cls = codes('class')
  const sex = codes('sex')
  const age = codes('age')
  const survived = codes('survived')
  const rows: number[][] = []
  const y: number[] = []
  for (let i = 0; i < cls.length; i++) {
    rows.push([cls[i], sex[i] === 0 ? 1 : 0, age[i]])
    y.push(survived[i])
  }
  return { rows, y }
}
