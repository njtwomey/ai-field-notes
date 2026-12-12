/**
 * Associative classification for the figures: class association rules (CARs), CBA's classifier builder M1 with its
 * trace, and CMAR's pruning and weighted χ² vote. A CAR `X → c` pairs a frequent condition set `X` (pre-mined by
 * `mineAntecedents`) with the class of highest confidence; it is kept when its support and confidence reach the
 * thresholds, and CARs are ranked by confidence, then support, then fewer conditions, then mining order (Liu, Hsu and Ma
 * 1998). M1 walks the ranked rules, appends each rule that classifies a remaining row correctly, removes the rows it
 * covers, and cuts the list after the rule with the fewest total errors (rules' errors plus the default's). CMAR (Li,
 * Han and Pei 2001) prunes a rule when an accepted more general rule ranks higher, when its χ² (omai
 * `chi2Contingency`, no continuity correction) is below a threshold or its confidence does not exceed the class
 * share, and by δ-database coverage; a row takes the class whose matching rules have the largest `Σ χ² · χ² / max χ²`.
 *
 * Stands in for missing engine functions (OMAI_ENGINE_GAPS.md ST-2: `classAssociationRules`, `cbaAlgorithm`,
 * `cbaModel`, `cmar`); omai `associationRules` mines itemset rules with their measures but has no class rules,
 * no CBA and no CMAR.
 */
import { chi2Contingency } from 'omai-engine/stats/tests'
import type { Interval } from './rule-figures'
import { type Antecedent, conditionsKey } from './rule-conditions'

/** A class association rule over the training rows. */
export type ClassAssociationRule = {
  /** The index of the condition set among the mined antecedents. */
  antecedent: number
  conditions: Interval[]
  mask: Uint8Array
  label: number
  /** Rows meeting the conditions, and those of them with class `label`. */
  condCount: number
  ruleCount: number
  /** `ruleCount / n` and `ruleCount / condCount`. */
  support: number
  confidence: number
}

/** The CARs of pre-mined condition sets, highest precedence first. */
export function classAssociationRules(
  antecedents: readonly Antecedent[],
  y: ArrayLike<number>,
  classes: number,
  options: { minSupport?: number; minConfidence?: number } = {},
): ClassAssociationRule[] {
  const minSupport = options.minSupport ?? 0.01
  const minConfidence = options.minConfidence ?? 0.5
  const n = y.length
  const out: (ClassAssociationRule & { order: number })[] = []
  antecedents.forEach((a, j) => {
    const counts = new Array<number>(classes).fill(0)
    let cond = 0
    for (let i = 0; i < n; i++) {
      if (a.mask[i]) {
        cond++
        counts[y[i]]++
      }
    }
    if (cond === 0) return
    let label = 0
    for (let c = 1; c < classes; c++) if (counts[c] > counts[label]) label = c
    const support = counts[label] / n
    const confidence = counts[label] / cond
    if (support + 1e-12 < minSupport || confidence + 1e-12 < minConfidence) return
    out.push({
      antecedent: j,
      conditions: a.conditions,
      mask: a.mask,
      label,
      condCount: cond,
      ruleCount: counts[label],
      support,
      confidence,
      order: j,
    })
  })
  out.sort(
    (r, s) =>
      s.confidence - r.confidence ||
      s.support - r.support ||
      r.conditions.length - s.conditions.length ||
      r.order - s.order,
  )
  return out.map(({ order: _order, ...rule }) => rule)
}

/** One ranked rule in M1: rows covered and correct among those left, kept or skipped, and the cut list's errors. */
export type CbaStep = {
  rule: number
  covered: number
  correct: number
  kept: boolean
  remaining: number
  /** For a kept rule, the default class and training errors of the list cut after it (−1 and NaN otherwise). */
  defaultLabel: number
  totalErrors: number
}

/** A CBA classifier (indices of its rules, default, errors) and the trace of its construction. */
export type CbaClassifier = { list: number[]; defaultLabel: number; errors: number; trace: CbaStep[]; cut: number }

function majority(y: ArrayLike<number>, active: Uint8Array, classes: number): { label: number; errors: number } {
  const counts = new Array<number>(classes).fill(0)
  let total = 0
  for (let i = 0; i < y.length; i++) {
    if (active[i]) {
      counts[y[i]]++
      total++
    }
  }
  let label = 0
  for (let c = 1; c < classes; c++) if (counts[c] > counts[label]) label = c
  return { label, errors: total - counts[label] }
}

/** CBA-CB's M1: select rules by database coverage and cut the list where the training errors are fewest. */
export function cbaBuild(rules: readonly ClassAssociationRule[], y: ArrayLike<number>, classes: number): CbaClassifier {
  const n = y.length
  const active = new Uint8Array(n).fill(1)
  let remaining = n
  let ruleErrors = 0
  const trace: CbaStep[] = []
  const kept: number[] = []
  let best = { at: -1, errors: Infinity, defaultLabel: majority(y, active, classes).label, length: 0 }
  for (let r = 0; r < rules.length && remaining > 0; r++) {
    const rule = rules[r]
    let covered = 0
    let correct = 0
    for (let i = 0; i < n; i++) {
      if (active[i] && rule.mask[i]) {
        covered++
        if (y[i] === rule.label) correct++
      }
    }
    if (correct === 0) {
      trace.push({ rule: r, covered, correct, kept: false, remaining, defaultLabel: -1, totalErrors: NaN })
      continue
    }
    for (let i = 0; i < n; i++) {
      if (active[i] && rule.mask[i]) {
        active[i] = 0
        remaining--
      }
    }
    ruleErrors += covered - correct
    kept.push(r)
    const d = majority(y, active, classes)
    const total = ruleErrors + d.errors
    trace.push({ rule: r, covered, correct, kept: true, remaining, defaultLabel: d.label, totalErrors: total })
    if (total < best.errors) best = { at: trace.length - 1, errors: total, defaultLabel: d.label, length: kept.length }
  }
  if (best.at < 0) {
    const d = majority(y, new Uint8Array(n).fill(1), classes)
    return { list: [], defaultLabel: d.label, errors: d.errors, trace, cut: -1 }
  }
  return { list: kept.slice(0, best.length), defaultLabel: best.defaultLabel, errors: best.errors, trace, cut: best.at }
}

/** CBA's predictions: the first covering rule of the list, else the default; `covers(rule, i)` tests coverage. */
export function cbaPredict(
  classifier: CbaClassifier,
  rules: readonly ClassAssociationRule[],
  covers: (rule: number, i: number) => boolean,
  n: number,
): number[] {
  const out: number[] = []
  for (let i = 0; i < n; i++) {
    const hit = classifier.list.find((r) => covers(r, i))
    out.push(hit === undefined ? classifier.defaultLabel : rules[hit].label)
  }
  return out
}

/**
 * The χ² of the 2 × 2 table (meets X or not) × (class c or not), by omai `chi2Contingency` without continuity
 * correction (0 when a margin is empty), and the largest value its margins allow (Li, Han and Pei 2001, §4).
 */
export function ruleChiSquare(
  condCount: number,
  ruleCount: number,
  classCount: number,
  n: number,
): { chi2: number; maxChi2: number } {
  const a = ruleCount
  const b = condCount - ruleCount
  const c = classCount - ruleCount
  const d = n - condCount - classCount + ruleCount
  const degenerate = condCount === 0 || condCount === n || classCount === 0 || classCount === n
  const chi2 = degenerate
    ? 0
    : chi2Contingency(
        [
          [a, b],
          [c, d],
        ],
        { correction: false },
      ).statistic
  const sp = condCount
  const sc = classCount
  const inv = (v: number) => (v > 0 ? 1 / v : 0)
  const e = inv(sp * sc) + inv(sp * (n - sc)) + inv((n - sp) * sc) + inv((n - sp) * (n - sc))
  const maxChi2 = (Math.min(sp, sc) - (sp * sc) / n) ** 2 * n * e
  return { chi2, maxChi2 }
}

/** A CMAR classifier: the selected rules with their χ² and largest χ², the default, and the counts pruned per step. */
export type CmarClassifier = {
  rules: number[]
  chi2: number[]
  maxChi2: number[]
  defaultLabel: number
  prunedGeneral: number
  prunedCorrelation: number
  prunedCoverage: number
}

/** CMAR's three pruning steps on the ranked CARs (`coverage` δ default 4, `chiSquare` threshold default 3.841). */
export function cmarBuild(
  rules: readonly ClassAssociationRule[],
  y: ArrayLike<number>,
  classes: number,
  options: { coverage?: number; chiSquare?: number } = {},
): CmarClassifier {
  const delta = options.coverage ?? 4
  const threshold = options.chiSquare ?? 3.841
  const n = y.length
  const classCount = new Array<number>(classes).fill(0)
  for (let i = 0; i < n; i++) classCount[y[i]]++
  const sets = rules.map((r) => new Set(r.conditions.map((c) => conditionsKey([c]))))
  let prunedGeneral = 0
  let prunedCorrelation = 0
  const stage: number[] = []
  const stats = new Map<number, { chi2: number; maxChi2: number }>()
  for (let r = 0; r < rules.length; r++) {
    if (stage.some((g) => [...sets[g]].every((k) => sets[r].has(k)))) {
      prunedGeneral++
      continue
    }
    const rule = rules[r]
    const s = ruleChiSquare(rule.condCount, rule.ruleCount, classCount[rule.label], n)
    if (s.chi2 < threshold || rule.confidence <= classCount[rule.label] / n) {
      prunedCorrelation++
      continue
    }
    stats.set(r, s)
    stage.push(r)
  }
  const count = new Int32Array(n)
  const active = new Uint8Array(n).fill(1)
  let left = n
  const selected: number[] = []
  for (const r of stage) {
    if (left === 0) break
    const rule = rules[r]
    let correct = false
    for (let i = 0; i < n; i++) if (active[i] && rule.mask[i] && y[i] === rule.label) correct = true
    if (!correct) continue
    selected.push(r)
    for (let i = 0; i < n; i++) {
      if (active[i] && rule.mask[i]) {
        count[i]++
        if (count[i] >= delta) {
          active[i] = 0
          left--
        }
      }
    }
  }
  let defaultLabel = 0
  for (let c = 1; c < classes; c++) if (classCount[c] > classCount[defaultLabel]) defaultLabel = c
  const stat = (r: number) => stats.get(r) ?? { chi2: 0, maxChi2: 0 }
  return {
    rules: selected,
    chi2: selected.map((r) => stat(r).chi2),
    maxChi2: selected.map((r) => stat(r).maxChi2),
    defaultLabel,
    prunedGeneral,
    prunedCorrelation,
    prunedCoverage: stage.length - selected.length,
  }
}

/** CMAR's prediction: the class whose matching rules have the largest weighted χ², else the default. */
export function cmarPredict(
  classifier: CmarClassifier,
  rules: readonly ClassAssociationRule[],
  covers: (rule: number, i: number) => boolean,
  n: number,
  classes: number,
): number[] {
  const out: number[] = []
  for (let i = 0; i < n; i++) {
    const score = new Array<number>(classes).fill(0)
    let any = false
    classifier.rules.forEach((r, k) => {
      if (!covers(r, i)) return
      any = true
      const m = classifier.maxChi2[k]
      score[rules[r].label] += m > 0 ? (classifier.chi2[k] * classifier.chi2[k]) / m : 0
    })
    if (!any) {
      out.push(classifier.defaultLabel)
      continue
    }
    let best = 0
    for (let c = 1; c < classes; c++) if (score[c] > score[best]) best = c
    out.push(best)
  }
  return out
}
