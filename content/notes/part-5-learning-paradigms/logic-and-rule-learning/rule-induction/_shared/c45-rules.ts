/**
 * C4.5rules (Quinlan 1987; 1993, chapter 5): a decision tree's leaf rules generalised, merged, selected and ordered,
 * recorded step by step. Each rule drops, one at a time, the condition whose deletion gives the smallest pessimistic
 * error `U_CF(E, N)` (the Clopper-Pearson upper limit, omai `betaincinv(E + 1, N − E, 1 − CF)`; `1 − CF^{1/N}` at
 * `E = 0`) while that error does not rise. Duplicates are merged. Each class keeps the subset of its rules with the
 * shortest description (rule bits `k log₂ c − log₂ k!` per rule, minus `log₂ m!` for their order, plus
 * `log₂ C(C, fp) + log₂ C(U, fn)` for the exceptions; exhaustive up to 12 rules, greedy deletion beyond). Classes are
 * ordered by false positives, and the default is the most frequent class among the rows no rule covers.
 *
 * Stands in for a missing engine function (OMAI_ENGINE_GAPS.md ST-2: `c45RulesAlgorithm(data, tree, { cf })` with
 * paths / generalise / merge / select / order events, `c45RuleModel` and `pessimisticError(n, e, cf)`); omai has the
 * leaf rules (`treeRuleSet`) but not their generalisation.
 */
import { betaincinv, lgamma } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import type { Interval } from './rule-figures'
import { type ClassRule, conditionsKey, coverMask, type RuleRows } from './rule-conditions'

/** C4.5's pessimistic error `U_CF(E, N)` (1 when `N = 0` or `E ≥ N`). */
export function pessimisticError(E: number, N: number, cf = 0.25): number {
  if (N <= 0) return 1
  if (E >= N) return 1
  if (E === 0) return 1 - Math.pow(cf, 1 / N)
  return item(betaincinv(E + 1, N - E, 1 - cf))
}

/** A rule's covered rows `N`, errors `E` and pessimistic error `U`. */
export type RuleError = { N: number; E: number; U: number }

/** The counts and pessimistic error of a rule on the rows. */
export function ruleError(rows: RuleRows, y: ArrayLike<number>, rule: ClassRule, cf = 0.25): RuleError {
  const m = coverMask(rows, rule.conditions)
  let N = 0
  let E = 0
  for (let i = 0; i < rows.length; i++)
    if (m[i]) {
      N++
      if (y[i] !== rule.label) E++
    }
  return { N, E, U: pessimisticError(E, N, cf) }
}

/** One deletion while generalising a rule. */
export type Deletion = { dropped: Interval; before: RuleError; after: RuleError; conditions: Interval[] }

/** Generalise a rule by deleting conditions while the pessimistic error does not rise. */
export function generaliseRule(
  rows: RuleRows,
  y: ArrayLike<number>,
  rule: ClassRule,
  cf = 0.25,
): { rule: ClassRule; deletions: Deletion[] } {
  let conds = rule.conditions.slice()
  let cur = ruleError(rows, y, { conditions: conds, label: rule.label }, cf)
  const deletions: Deletion[] = []
  while (conds.length > 0) {
    let best = -1
    let bestErr: RuleError | null = null
    for (let j = 0; j < conds.length; j++) {
      const without = conds.filter((_, k) => k !== j)
      const e = ruleError(rows, y, { conditions: without, label: rule.label }, cf)
      if (!bestErr || e.U < bestErr.U) {
        best = j
        bestErr = e
      }
    }
    if (best < 0 || !bestErr || bestErr.U > cur.U + 1e-12) break
    const dropped = conds[best]
    conds = conds.filter((_, k) => k !== best)
    deletions.push({ dropped, before: cur, after: bestErr, conditions: conds.slice() })
    cur = bestErr
  }
  return { rule: { conditions: conds, label: rule.label }, deletions }
}

/** A step of `c45Rules`. */
export type TreeRulesStep =
  | { kind: 'paths'; rules: ClassRule[] }
  | { kind: 'generalise'; index: number; deletion: Deletion; rules: ClassRule[] }
  | { kind: 'merge'; removed: number; rules: ClassRule[] }
  | { kind: 'select'; label: number; kept: number[]; dropped: number[]; bits: number; rules: ClassRule[] }
  | { kind: 'order'; rules: ClassRule[]; defaultLabel: number; falsePositives: Record<number, number> }

/** The ordered rules, the default class and every step. */
export type TreeRulesResult = { rules: ClassRule[]; defaultLabel: number; trace: TreeRulesStep[] }

const copy = (r: ClassRule): ClassRule => ({ conditions: r.conditions.slice(), label: r.label })

const LG = new Map<number, number>()
/** `ln Γ(x)` (omai `lgamma`), cached for the integer arguments the subset search repeats. */
function lg(x: number): number {
  let v = LG.get(x)
  if (v === undefined) {
    v = item(lgamma(x))
    LG.set(x, v)
  }
  return v
}
const log2Factorial = (k: number) => lg(k + 1) / Math.LN2
const log2Choose = (n: number, k: number) => (k < 0 || k > n ? 0 : (lg(n + 1) - lg(k + 1) - lg(n - k + 1)) / Math.LN2)

/** The bits of one class's rule subset: its rules plus its exceptions on all rows. */
function classSubsetBits(
  n: number,
  y: ArrayLike<number>,
  label: number,
  masks: Uint8Array[],
  lengths: number[],
  candidates: number,
): number {
  let C = 0
  let fp = 0
  let fn = 0
  for (let i = 0; i < n; i++) {
    if (masks.some((m) => m[i])) {
      C++
      if (y[i] !== label) fp++
    } else if (y[i] === label) fn++
  }
  const theory =
    lengths.reduce((a, k) => a + k * Math.log2(candidates) - log2Factorial(k), 0) - log2Factorial(lengths.length)
  return theory + log2Choose(C, fp) + log2Choose(n - C, fn)
}

/**
 * C4.5rules (see the module comment) on the tree's leaf rules, each labelled by its leaf's majority class.
 * `candidates` is the number of candidate conditions per condition (default the distinct conditions of the paths).
 */
export function c45Rules(
  rows: RuleRows,
  y: ArrayLike<number>,
  paths: readonly ClassRule[],
  options: { cf?: number; candidates?: number } = {},
): TreeRulesResult {
  const cf = options.cf ?? 0.25
  const trace: TreeRulesStep[] = []
  let rules = paths.map(copy)
  trace.push({ kind: 'paths', rules: rules.map(copy) })
  rules.forEach((r, index) => {
    const g = generaliseRule(rows, y, r, cf)
    for (const deletion of g.deletions) {
      rules[index] = { conditions: deletion.conditions, label: r.label }
      trace.push({ kind: 'generalise', index, deletion, rules: rules.map(copy) })
    }
  })
  const seen = new Set<string>()
  const merged: ClassRule[] = []
  for (const r of rules) {
    const k = `${r.label}#${conditionsKey(r.conditions)}`
    if (seen.has(k)) continue
    seen.add(k)
    merged.push(r)
  }
  if (merged.length < rules.length)
    trace.push({ kind: 'merge', removed: rules.length - merged.length, rules: merged.map(copy) })
  rules = merged
  const distinct = new Set(paths.flatMap((r) => r.conditions.map((c) => conditionsKey([c])))).size
  const candidates = Math.max(2, options.candidates ?? distinct)
  let K = 2
  for (let i = 0; i < y.length; i++) K = Math.max(K, y[i] + 1)
  const masks = rules.map((r) => coverMask(rows, r.conditions))
  const chosen: number[] = []
  const falsePositives: Record<number, number> = {}
  for (let label = 0; label < K; label++) {
    const own = rules.map((r, i) => (r.label === label ? i : -1)).filter((i) => i >= 0)
    if (own.length === 0) continue
    const bits = (subset: number[]) =>
      classSubsetBits(
        rows.length,
        y,
        label,
        subset.map((i) => masks[i]),
        subset.map((i) => rules[i].conditions.length),
        candidates,
      )
    let best = own
    let bestBits = bits(own)
    if (own.length <= 12) {
      for (let mask = 0; mask < 1 << own.length; mask++) {
        const subset = own.filter((_, k) => mask & (1 << k))
        const b = bits(subset)
        if (b < bestBits - 1e-12) {
          best = subset
          bestBits = b
        }
      }
    } else {
      let improved = true
      while (improved) {
        improved = false
        for (const i of best) {
          const subset = best.filter((j) => j !== i)
          const b = bits(subset)
          if (b < bestBits) {
            best = subset
            bestBits = b
            improved = true
            break
          }
        }
      }
    }
    const kept = best
    trace.push({
      kind: 'select',
      label,
      kept,
      dropped: own.filter((i) => !kept.includes(i)),
      bits: bestBits,
      rules: rules.map(copy),
    })
    chosen.push(...kept)
    let fp = 0
    for (let i = 0; i < rows.length; i++) if (y[i] !== label && kept.some((k) => masks[k][i])) fp++
    falsePositives[label] = fp
  }
  const classOrder = Object.keys(falsePositives)
    .map(Number)
    .sort((a, b) => falsePositives[a] - falsePositives[b] || a - b)
  const ordered = classOrder.flatMap((label) => chosen.filter((i) => rules[i].label === label).map((i) => rules[i]))
  const orderedMasks = ordered.map((r) => coverMask(rows, r.conditions))
  const left = new Array<number>(K).fill(0)
  const all = new Array<number>(K).fill(0)
  for (let i = 0; i < rows.length; i++) {
    all[y[i]]++
    if (!orderedMasks.some((m) => m[i])) left[y[i]]++
  }
  // The most frequent class among the rows left, ties to the more frequent class overall, then the smaller index.
  let defaultLabel = 0
  for (let k = 1; k < K; k++)
    if (left[k] > left[defaultLabel] || (left[k] === left[defaultLabel] && all[k] > all[defaultLabel])) defaultLabel = k
  trace.push({ kind: 'order', rules: ordered.map(copy), defaultLabel, falsePositives })
  return { rules: ordered, defaultLabel, trace }
}
