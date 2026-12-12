/**
 * Subgroup discovery over a table in the note's description language. A selector tests one attribute: `=` a level of
 * a nominal attribute, or `≥` or `≤` a cut point of a numeric one, the cut points being data values at equal
 * frequencies (the value at position ⌊jm/b⌋ of the m sorted values, j = 1 … b − 1, strictly between the smallest and
 * the largest, repeats dropped). A description is a conjunction in canonical order (by attribute, then `=`, `≥`, `≤`),
 * extended only by selectors after its last one: at most one selector per attribute and operator, nothing beside an
 * `=`, and `≥` then `≤` on one attribute an interval with the upper cut above the lower. Covers are 0/1 per row,
 * memoised. The top k by the Klösgen quality `(n/N)^a (p − p₀)` (omai `subgroupQuality('klosgen', a)`) come from omai
 * `refinementExhaustive` with the optimistic estimate `(n⁺/N)^a (1 − p₀)`, admissible for 0 ≤ a ≤ 1.
 *
 * Stands in for a missing engine function: omai `columnSelectors` cuts numeric columns at midpoints between data
 * values with `<=` and `>`, and its `conjunctions` problem never puts two selectors on one attribute, so the note's
 * selectors (`age ≥ 52`, cut points 34, 52 and 67) and intervals (`age ≥ 34 ∧ age ≤ 52`) cannot be written
 * (wanted: `columnSelectors` options `cuts: 'midpoint' | 'data'` and `intervals: true`, and a `subgroupProblem` over
 * them with the Klösgen optimistic estimate for any a in [0, 1]).
 */
import { subgroupQuality } from 'omai-engine/patterns'
import { type RefinementProblem, refinementExhaustive } from 'omai-engine/search'

/** One test on one attribute. */
export type Selector = { readonly attribute: string; readonly op: '=' | '≥' | '≤'; readonly value: string | number }
/** A conjunction of selectors in canonical order; the empty description covers every row. */
export type Description = readonly Selector[]

/** The language of a table: its single selectors, covers and canonical refinements. */
export type SelectorLanguage = {
  readonly rows: number
  /** The single selectors, in canonical order. */
  readonly selectors: readonly Selector[]
  /** The cut points of each numeric attribute. */
  readonly cuts: ReadonlyMap<string, readonly number[]>
  /** 0/1 per row: the rows a description covers. */
  cover(d: Description): Uint8Array
  /** `d` extended by each selector that may follow its last one. */
  refinements(d: Description): Description[]
  /** `d`'s selectors in canonical order (a description written by hand). */
  canonical(d: Description): Description
}

const OPS = ['=', '≥', '≤'] as const

/** The key of a description: its selectors with exact values, joined by `∧` (`∅` when empty). */
export const descriptionKey = (d: Description): string =>
  d.length ? d.map((s) => `${s.attribute} ${s.op} ${s.value}`).join(' ∧ ') : '∅'

/** A description for display, numeric values to `digits` significant digits; `everything` when empty. */
export function formatDescription(d: Description, digits = 3): string {
  if (!d.length) return 'everything'
  return d
    .map((s) => `${s.attribute} ${s.op} ${typeof s.value === 'number' ? Number(s.value.toPrecision(digits)) : s.value}`)
    .join(' ∧ ')
}

/** Equal-frequency cut points of numeric values (see the module comment). */
function cutPoints(values: readonly number[], bins: number): number[] {
  const sorted = Float64Array.from(values.filter(Number.isFinite)).sort()
  const m = sorted.length
  const out: number[] = []
  for (let j = 1; j < bins && m > 0; j++) {
    const c = sorted[Math.min(m - 1, Math.floor((j * m) / bins))]
    if (c > sorted[0] && c < sorted[m - 1] && c !== out[out.length - 1]) out.push(c)
  }
  return out
}

/** The rows of a 0/1 cover. */
export function coverSize(c: ArrayLike<number>): number {
  let n = 0
  for (let i = 0; i < c.length; i++) n += c[i]
  return n
}

/** The rows of a 0/1 cover whose target is positive. */
export function coverPositives(c: ArrayLike<number>, target: ArrayLike<number>): number {
  let n = 0
  for (let i = 0; i < c.length; i++) if (c[i] && target[i]) n++
  return n
}

/** The description language of a table: every column not excluded is an attribute, numeric unless it holds strings. */
export function selectorLanguage(
  table: Readonly<Record<string, readonly (string | number)[]>>,
  options: { exclude?: readonly string[]; bins?: number } = {},
): SelectorLanguage {
  const bins = options.bins ?? 4
  const names = Object.keys(table).filter((k) => !(options.exclude ?? []).includes(k))
  const rows = table[names[0]]?.length ?? 0
  const attributes = names.map((name) => {
    const v = table[name]
    if (v.every((x) => typeof x === 'number'))
      return { name, numeric: true, levels: [], cuts: cutPoints(v as number[], bins) }
    const levels = [...new Set(v)].sort((a, b) => String(a).localeCompare(String(b)))
    return { name, numeric: false, levels, cuts: [] as number[] }
  })
  const index = new Map(attributes.map((a, i) => [a.name, i]))
  const ordinal = (s: Selector) => (index.get(s.attribute) ?? 0) * 4 + OPS.indexOf(s.op) + (s.op === '=' ? 0 : 1)
  const selectorCovers = new Map<string, Uint8Array>()
  const selectorCover = (s: Selector): Uint8Array => {
    const key = descriptionKey([s])
    let c = selectorCovers.get(key)
    if (c) return c
    const col = table[s.attribute]
    const v = s.value
    c = new Uint8Array(rows)
    for (let i = 0; i < rows; i++) {
      const x = col[i]
      c[i] = (s.op === '=' ? x === v : s.op === '≥' ? x >= v : x <= v) ? 1 : 0
    }
    selectorCovers.set(key, c)
    return c
  }
  const all = new Uint8Array(rows).fill(1)
  const covers = new Map<string, Uint8Array>()
  const cover = (d: Description): Uint8Array => {
    if (!d.length) return all
    const key = descriptionKey(d)
    let c = covers.get(key)
    if (c) return c
    const parent = cover(d.slice(0, -1))
    const last = selectorCover(d[d.length - 1])
    c = new Uint8Array(rows)
    for (let i = 0; i < rows; i++) c[i] = parent[i] & last[i]
    if (covers.size > 200_000) covers.clear()
    covers.set(key, c)
    return c
  }
  const extensions = (d: Description): Selector[] => {
    const last = d.length ? d[d.length - 1] : null
    const after = last ? ordinal(last) : -1
    const out: Selector[] = []
    for (let ai = last ? (index.get(last.attribute) ?? 0) : 0; ai < attributes.length; ai++) {
      const a = attributes[ai]
      if (last && last.attribute === a.name && last.op === '=') continue
      if (!a.numeric) {
        if (ai * 4 > after) for (const v of a.levels) out.push({ attribute: a.name, op: '=', value: v })
      } else {
        if (ai * 4 + 2 > after) for (const c of a.cuts) out.push({ attribute: a.name, op: '≥', value: c })
        if (ai * 4 + 3 > after) {
          const lower = last && last.attribute === a.name && last.op === '≥' ? (last.value as number) : -Infinity
          for (const c of a.cuts) if (c > lower) out.push({ attribute: a.name, op: '≤', value: c })
        }
      }
    }
    return out
  }
  return {
    rows,
    selectors: extensions([]),
    cuts: new Map(attributes.filter((a) => a.numeric).map((a) => [a.name, a.cuts])),
    cover,
    refinements: (d) => extensions(d).map((s) => [...d, s]),
    canonical: (d) => [...d].sort((a, b) => ordinal(a) - ordinal(b)),
  }
}

/** A subgroup: its description, quality, size, positive rows and cover. */
export type Subgroup = {
  readonly description: Description
  readonly key: string
  readonly quality: number
  readonly size: number
  readonly positives: number
  readonly cover: Uint8Array
}

/** The Klösgen quality (omai `subgroupQuality('klosgen', a)`) of a description over a 0/1 target. */
export function subgroupOf(
  language: SelectorLanguage,
  target: ArrayLike<number>,
  a: number,
  description: Description,
): Subgroup {
  const total = target.length
  const totalPositives = coverPositives(new Uint8Array(total).fill(1), target)
  const cover = language.cover(description)
  const size = coverSize(cover)
  const positives = coverPositives(cover, target)
  const quality = subgroupQuality('klosgen', a)({ size, positives, total, totalPositives })
  return { description, key: descriptionKey(description), quality, size, positives, cover }
}

/**
 * The top k subgroups by the Klösgen quality with size exponent a, exhaustively to `maxDepth` selectors with at
 * least `minSupport` rows, by omai `refinementExhaustive` with optimistic-estimate pruning.
 */
export function topSubgroups(
  language: SelectorLanguage,
  target: ArrayLike<number>,
  options: { a: number; k: number; maxDepth: number; minSupport: number },
): Subgroup[] {
  const { a, k, maxDepth, minSupport } = options
  const N = target.length
  const p0 = coverPositives(new Uint8Array(N).fill(1), target) / N
  const of = (d: Description) => subgroupOf(language, target, a, d)
  const problem: RefinementProblem<Description> = {
    root: [],
    refine: (d) => language.refinements(d),
    quality: (d) => of(d).quality,
    optimisticEstimate: (d) => (coverPositives(language.cover(d), target) / N) ** a * (1 - p0),
    isValid: (d) => coverSize(language.cover(d)) >= minSupport,
    coverage: (d) => language.cover(d),
    key: descriptionKey,
    label: (d) => formatDescription(d),
  }
  const result = refinementExhaustive(problem, { k, maxDepth, maxExpansions: 10_000_000 })
  return result.top.map((t) => of(t.pattern))
}
