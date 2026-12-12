/**
 * Interval conditions and their bookkeeping for the rule-induction figures. A condition is the interval
 * `lower < x[feature] ≤ upper` (`Interval` of rule-figures.ts): numeric features give the threshold pairs
 * `x ≤ q` and `x > q` at inner quantile cuts, nominal features coded 0 … L − 1 give `x = v` as the interval
 * `(v − ½, v + ½]`. Covers are computed by omai `coverageOf` on the equivalent literals, quantiles by omai
 * `quantile` and frequent conjunctions by omai `apriori`.
 *
 * Stands in for missing engine functions (OMAI_ENGINE_GAPS.md ST-2): omai's rule learners take literals and mine
 * their own vocabulary (`mineAntecedents` drops conjunctions with the same cover as a shorter one, so it finds 25
 * two-condition Titanic antecedents where the notes count 26), and have no quantile-cut threshold literals.
 */
import { apriori } from 'omai-engine/patterns'
import { coverageOf, type Literal } from 'omai-engine/rules'
import { quantile } from 'omai-engine/stats'
import type { Interval } from './rule-figures'

/** Rows of numbers, one per example, each indexed by feature. */
export type RuleRows = readonly ArrayLike<number>[]

/** A classification rule: a conjunction of conditions and the class it predicts. */
export type ClassRule = { conditions: Interval[]; label: number }

/** A pre-mined antecedent: a frequent conjunction, the rows it covers and its support. */
export type Antecedent = { conditions: Interval[]; mask: Uint8Array; support: number }

/** The omai literals of a conjunction of intervals (a finite lower end is `>`, a finite upper end `<=`). */
export function literalsOf(rule: readonly Interval[]): Literal[] {
  const out: Literal[] = []
  for (const c of rule) {
    if (Number.isFinite(c.lower)) out.push({ feature: c.feature, op: '>', value: c.lower })
    if (Number.isFinite(c.upper)) out.push({ feature: c.feature, op: '<=', value: c.upper })
  }
  return out
}

const FLAT = new WeakMap<RuleRows, { data: Float64Array; d: number }>()

/** The rows as one row-major array (cached per rows array). */
function flat(rows: RuleRows): { data: Float64Array; d: number } {
  const hit = FLAT.get(rows)
  if (hit) return hit
  const d = rows.length > 0 ? rows[0].length : 0
  const data = new Float64Array(rows.length * d)
  rows.forEach((r, i) => {
    for (let j = 0; j < d; j++) data[i * d + j] = r[j]
  })
  const out = { data, d }
  FLAT.set(rows, out)
  return out
}

/** The rows a conjunction covers, as a 0/1 mask (the empty rule covers every row): omai `coverageOf`. */
export function coverMask(rows: RuleRows, rule: readonly Interval[]): Uint8Array {
  if (rows.length === 0) return new Uint8Array(0)
  const { data, d } = flat(rows)
  return coverageOf(literalsOf(rule), data, d)
}

/** The elementwise AND of two masks: the cover of the conjunction of their rules. */
export function andMask(a: Uint8Array, b: Uint8Array): Uint8Array {
  const m = new Uint8Array(a.length)
  for (let i = 0; i < a.length; i++) m[i] = a[i] & b[i]
  return m
}

/** Whether a row meets every condition of a rule. */
export function satisfies(row: ArrayLike<number>, rule: readonly Interval[]): boolean {
  for (const p of rule) {
    const v = row[p.feature]
    if (!(v > p.lower && v <= p.upper)) return false
  }
  return true
}

/**
 * The covered positives `p` and negatives `n` of a mask, and the totals `P` and `N`, among the active rows (all
 * rows when `active` is left out).
 */
export function ruleCounts(
  mask: Uint8Array,
  positive: ArrayLike<boolean | number>,
  active?: Uint8Array,
): { p: number; n: number; P: number; N: number } {
  let p = 0
  let n = 0
  let P = 0
  let N = 0
  for (let i = 0; i < mask.length; i++) {
    if (active && !active[i]) continue
    const pos = Boolean(positive[i])
    if (pos) P++
    else N++
    if (mask[i]) {
      if (pos) p++
      else n++
    }
  }
  return { p, n, P, N }
}

/**
 * Threshold conditions `x ≤ q` and `x > q` at each feature's distinct inner quantile cuts `q = k / bins`
 * (k = 1 … bins − 1, omai `quantile` with linear interpolation), feature by feature, each `≤` before its `>`.
 */
export function thresholdConditions(rows: RuleRows, bins = 8): Interval[] {
  const d = rows.length > 0 ? rows[0].length : 0
  const out: Interval[] = []
  for (let feature = 0; feature < d; feature++) {
    const col = rows.map((r) => r[feature])
    const cuts = new Set(Array.from({ length: bins - 1 }, (_, k) => quantile(col, (k + 1) / bins)))
    for (const q of cuts) {
      out.push({ feature, lower: -Infinity, upper: q })
      out.push({ feature, lower: q, upper: Infinity })
    }
  }
  return out
}

/** Equality conditions `x = v` for nominal features coded 0 … L − 1, as the intervals `(v − ½, v + ½]`. */
export function nominalConditions(levels: readonly number[], features?: readonly number[]): Interval[] {
  const out: Interval[] = []
  levels.forEach((L, k) => {
    const feature = features?.[k] ?? k
    for (let v = 0; v < L; v++) out.push({ feature, lower: v - 0.5, upper: v + 0.5 })
  })
  return out
}

/** A rule with the intervals on one feature intersected, one per feature, sorted by feature. */
export function simplifyRule(rule: readonly Interval[]): Interval[] {
  const by = new Map<number, Interval>()
  for (const p of rule) {
    const q = by.get(p.feature)
    by.set(
      p.feature,
      q ? { feature: p.feature, lower: Math.max(q.lower, p.lower), upper: Math.min(q.upper, p.upper) } : { ...p },
    )
  }
  return [...by.values()].sort((a, b) => a.feature - b.feature)
}

/** A key of a conjunction independent of the order of its conditions. */
export function conditionsKey(conditions: readonly Interval[]): string {
  return conditions
    .map((c) => `${c.feature}:${c.lower}:${c.upper}`)
    .sort()
    .join('|')
}

/** Display options of `ruleText`: feature names, level names of nominal features (by feature) and decimals. */
export type RuleTextOptions = {
  names?: readonly string[]
  levels?: Readonly<Record<number, readonly string[]>>
  digits?: number
}

/**
 * A conjunction as text, `x1 ≤ 0.50 ∧ x2 > 0.10` or `class = 1st ∧ sex = female` (`true` for the empty rule); an
 * interval over several named levels prints as `name ∈ {…}`.
 */
export function ruleText(rule: readonly Interval[], options: RuleTextOptions = {}): string {
  if (rule.length === 0) return 'true'
  const digits = options.digits ?? 2
  const f = (v: number) => v.toFixed(digits)
  return rule
    .map((c) => {
      const name = options.names?.[c.feature] ?? `x${c.feature + 1}`
      const lv = options.levels?.[c.feature]
      if (lv && Number.isFinite(c.lower) && Number.isFinite(c.upper)) {
        const values = lv.filter((_, v) => v > c.lower && v <= c.upper)
        return values.length === 1 ? `${name} = ${values[0]}` : `${name} ∈ {${values.join(', ')}}`
      }
      if (c.lower === -Infinity) return `${name} ≤ ${f(c.upper)}`
      if (c.upper === Infinity) return `${name} > ${f(c.lower)}`
      return `${f(c.lower)} < ${name} ≤ ${f(c.upper)}`
    })
    .join(' ∧ ')
}

/** An ordered rule list applied to rows: the first rule a row meets gives its class, else the default. */
export function applyClassRules(rules: readonly ClassRule[], defaultLabel: number, rows: RuleRows): Int32Array {
  const masks = rules.map((r) => coverMask(rows, r.conditions))
  const out = new Int32Array(rows.length)
  for (let i = 0; i < rows.length; i++) {
    const k = masks.findIndex((m) => m[i])
    out[i] = k >= 0 ? rules[k].label : defaultLabel
  }
  return out
}

/**
 * Every conjunction of at most `maxLength` of the single conditions `items` covering at least `minSupport` of the
 * rows, mined by omai `apriori` over the conditions each row meets; two conditions on one feature are never combined,
 * and conjunctions with the same cover as a shorter one are kept. Shortest first, then in the order of `items`.
 */
export function mineAntecedents(
  rows: RuleRows,
  items: readonly Interval[],
  options: { minSupport?: number; maxLength?: number } = {},
): Antecedent[] {
  const minSupport = options.minSupport ?? 0.01
  const maxLength = options.maxLength ?? 2
  const n = rows.length
  const masks = items.map((c) => coverMask(rows, [c]))
  const transactions = Array.from({ length: n }, (_, i) => items.flatMap((_, j) => (masks[j][i] ? [j] : [])))
  const sets = apriori(transactions, { minSupport, maxLength })
  const out: Antecedent[] = []
  for (const s of sets) {
    const idx = [...s.items]
    if (idx.some((j, k) => idx.slice(0, k).some((i) => items[i].feature === items[j].feature))) continue
    let mask = masks[idx[0]]
    for (const j of idx.slice(1)) mask = andMask(mask, masks[j])
    out.push({ conditions: idx.map((j) => items[j]), mask, support: s.count / n })
  }
  return out
}
