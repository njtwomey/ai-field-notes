/**
 * The description language of the subgroup pages, composed from omai-engine: a selector tests one attribute (nominal
 * `=` or `≠` a level, numeric `≥` or `≤` a cut point), a description is a conjunction of selectors, and its cover is
 * the rows satisfying every selector, a 0/1 vector (omai-engine's coverage convention). Numeric cut points come from
 * omai-engine's `quantile` (equal frequency) or `linspace` (equal width), or are recomputed inside the description being
 * refined (`on-the-fly`); refinement is canonical (selectors ordered by attribute and operator, a description extended
 * only after its last selector), so the language plugs into omai-engine's refinement searches as a `RefinementProblem`.
 *
 * omai-engine/patterns has `columnSelectors` and `conjunctions` (fixed `≤`/`>` midpoint thresholds, no `≠`, no
 * intervals, no on-the-fly cuts); this interval language with canonical refinements is recorded as an engine gap.
 */
import { coverageSimilarity } from 'omai-engine/search'
import { quantile } from 'omai-engine/stats'
import { linspace, toFlat } from 'omai-engine/tensor'

/** A selector's test: nominal `=` and `≠`, numeric `≥` and `≤`. */
export type SelectorOp = '=' | '≠' | '≥' | '≤'

/** One test on one attribute. */
export interface Selector {
  readonly attribute: string
  readonly op: SelectorOp
  readonly value: string | number
}

/** A conjunction of selectors in canonical order; the empty description covers every row. */
export type Description = readonly Selector[]

/** The rows a description covers: 1 inside, 0 outside. */
export type Cover = Uint8Array

/** How numeric attributes get their cut points. */
export type Discretisation = 'equal-frequency' | 'equal-width' | 'on-the-fly'

/** A table: one column per name, numbers or strings. */
export type Table = Readonly<Record<string, readonly (string | number)[]>>

/** An attribute of the language. */
export interface LanguageAttribute {
  readonly name: string
  readonly kind: 'nominal' | 'numeric'
  /** Nominal: the levels, sorted. */
  readonly levels: readonly (string | number)[]
  /** Numeric: the fixed cut points, ascending (empty with `on-the-fly`). */
  readonly cuts: readonly number[]
}

/** A description language over a table, with memoised covers. */
export interface SelectorLanguage {
  readonly rows: number
  readonly attributes: readonly LanguageAttribute[]
  readonly discretisation: Discretisation
  readonly bins: number
  readonly negations: boolean
  cover(d: Description): Cover
  refinements(d: Description): Description[]
  canonical(d: Description): Description
}

const OPS: readonly SelectorOp[] = ['=', '≠', '≥', '≤']

/** The key of a selector: two selectors are the same test when their keys are equal. */
export const selectorKey = (s: Selector): string => `${s.attribute} ${s.op} ${s.value}`

/** The key of a description (its selectors' keys joined by ∧; ∅ for the empty one). */
export const descriptionKey = (d: Description): string => (d.length ? d.map(selectorKey).join(' ∧ ') : '∅')

/** A description for display, cut points to `digits` significant digits; `everything` for the empty one. */
export function formatDescription(d: Description, digits = 3): string {
  if (!d.length) return 'everything'
  return d
    .map((s) => `${s.attribute} ${s.op} ${typeof s.value === 'number' ? Number(s.value.toPrecision(digits)) : s.value}`)
    .join(' ∧ ')
}

/** True when `s` may join `d`: at most one selector per attribute and operator, nothing beside an `=`. */
export function compatibleSelector(d: Description, s: Selector): boolean {
  for (const p of d) if (p.attribute === s.attribute && (p.op === s.op || p.op === '=' || s.op === '=')) return false
  return true
}

/** The rows in a cover. */
export function coverCount(c: Cover): number {
  let n = 0
  for (let i = 0; i < c.length; i++) n += c[i] ?? 0
  return n
}

/** The Jaccard index of two covers (omai-engine's `coverageSimilarity`). */
export const coverJaccard = (a: Cover, b: Cover): number => coverageSimilarity(a, b)

/**
 * Cut points of a numeric column: `equal-frequency` (omai-engine's inverted-CDF quantiles at 1/b, ..., (b - 1)/b,
 * neither the minimum nor the maximum, repeats dropped) or `equal-width` (the inner points of `linspace(lo, hi, b + 1)`).
 */
export function cutPoints(xs: readonly number[], bins: number, method: 'equal-frequency' | 'equal-width'): number[] {
  const v = xs.filter((x) => Number.isFinite(x))
  if (!v.length || bins < 2) return []
  const lo = Math.min(...v)
  const hi = Math.max(...v)
  if (!(hi > lo)) return []
  if (method === 'equal-width') return toFlat(linspace(lo, hi, bins + 1)).slice(1, -1)
  const levels = Array.from({ length: bins - 1 }, (_, j) => (j + 1) / bins)
  const out: number[] = []
  for (const c of toFlat(quantile(v, levels, { method: 'inverted_cdf' })))
    if (c > lo && c < hi && c !== out[out.length - 1]) out.push(c)
  return out
}

/** Options of {@link selectorLanguage}. */
export interface LanguageOptions {
  /** Columns that are not attributes (the targets). */
  readonly exclude?: readonly string[]
  readonly discretisation?: Discretisation
  /** Intervals per numeric attribute (default 4). */
  readonly bins?: number
  /** Also generate `≠` selectors for nominal attributes (default false). */
  readonly negations?: boolean
}

/** The description language of a table: every column not excluded is an attribute. */
export function selectorLanguage(table: Table, options: LanguageOptions = {}): SelectorLanguage {
  const discretisation = options.discretisation ?? 'equal-frequency'
  const bins = options.bins ?? 4
  const negations = options.negations ?? false
  const exclude = new Set(options.exclude ?? [])
  const names = Object.keys(table).filter((k) => !exclude.has(k))
  const columns = new Map(names.map((k) => [k, table[k] ?? []] as const))
  const rows = columns.get(names[0] ?? '')?.length ?? 0
  const attributes: LanguageAttribute[] = names.map((name) => {
    const v = columns.get(name) ?? []
    if (!v.every((x) => typeof x === 'number')) {
      const levels = [...new Set(v)].sort((a, b) =>
        typeof a === 'number' && typeof b === 'number' ? a - b : String(a).localeCompare(String(b)),
      )
      return { name, kind: 'nominal', levels, cuts: [] }
    }
    const cuts = discretisation === 'on-the-fly' ? [] : cutPoints(v as number[], bins, discretisation)
    return { name, kind: 'numeric', levels: [], cuts }
  })
  const index = new Map(attributes.map((a, i) => [a.name, i]))
  const ordinal = (s: Selector) => (index.get(s.attribute) ?? 0) * 4 + OPS.indexOf(s.op)
  const selectorCovers = new Map<string, Cover>()
  const selectorCover = (s: Selector): Cover => {
    const key = selectorKey(s)
    const hit = selectorCovers.get(key)
    if (hit) return hit
    const col = columns.get(s.attribute) ?? []
    const v = s.value
    const test: (x: string | number) => boolean =
      s.op === '='
        ? (x) => x === v
        : s.op === '≠'
          ? (x) => x !== v
          : s.op === '≥'
            ? (x) => (x as number) >= (v as number)
            : (x) => (x as number) <= (v as number)
    const c = Uint8Array.from(col, (x) => (test(x) ? 1 : 0))
    selectorCovers.set(key, c)
    return c
  }
  const all = new Uint8Array(rows).fill(1)
  const covers = new Map<string, Cover>()
  const cover = (d: Description): Cover => {
    const last = d[d.length - 1]
    if (!last) return all
    const key = descriptionKey(d)
    const hit = covers.get(key)
    if (hit) return hit
    const parent = cover(d.slice(0, -1))
    const s = selectorCover(last)
    const c = parent.map((p, i) => p & (s[i] ?? 0))
    if (covers.size > 200_000) covers.clear()
    covers.set(key, c)
    return c
  }
  /** Numeric cuts for refining d: fixed, or the equal-frequency cuts of the values d covers. */
  const cutsFor = (a: LanguageAttribute, d: Description): readonly number[] => {
    if (discretisation !== 'on-the-fly') return a.cuts
    const col = (columns.get(a.name) ?? []) as readonly number[]
    const c = cover(d)
    return cutPoints(
      col.filter((_, i) => c[i] === 1),
      bins,
      'equal-frequency',
    )
  }
  const extensions = (d: Description): Selector[] => {
    const last = d[d.length - 1]
    const after = last ? ordinal(last) : -1
    const out: Selector[] = []
    for (let ai = last ? (index.get(last.attribute) ?? 0) : 0; ai < attributes.length; ai++) {
      const a = attributes[ai]
      if (!a) continue
      if (last && last.attribute === a.name && last.op === '=') continue
      if (a.kind === 'nominal') {
        if (ai * 4 > after) for (const v of a.levels) out.push({ attribute: a.name, op: '=', value: v })
        if (negations && ai * 4 + 1 > after)
          for (const v of a.levels) out.push({ attribute: a.name, op: '≠', value: v })
      } else {
        const cuts = cutsFor(a, d)
        if (ai * 4 + 2 > after) for (const c of cuts) out.push({ attribute: a.name, op: '≥', value: c })
        if (ai * 4 + 3 > after) {
          const lower = last && last.attribute === a.name && last.op === '≥' ? (last.value as number) : -Infinity
          for (const c of cuts) if (c > lower) out.push({ attribute: a.name, op: '≤', value: c })
        }
      }
    }
    return out
  }
  return {
    rows,
    attributes,
    discretisation,
    bins,
    negations,
    cover,
    refinements: (d) => extensions(d).map((s) => [...d, s]),
    canonical: (d) => [...d].sort((a, b) => ordinal(a) - ordinal(b)),
  }
}
