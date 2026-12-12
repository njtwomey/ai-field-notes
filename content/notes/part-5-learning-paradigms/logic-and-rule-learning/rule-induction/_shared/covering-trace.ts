/**
 * Sequential covering (separate and conquer) with a beam search per rule, as in CN2 (Clark and Niblett 1989; Clark and
 * Boswell 1991), recorded one search depth, acceptance or removal at a time for a figure to step through. Each rule
 * starts empty and is specialised one condition at a time: every beam member is extended by every candidate condition,
 * each extension is scored on the rows still in play (`ruleQuality` of rule-measures.ts, on omai `ruleQuality`), and
 * the best `beam` are kept. The best rule of any depth is learned if it beats the empty rule (and passes CN2's
 * likelihood-ratio test when `significance` is set). In `ordered` mode a rule predicts its majority class and every
 * covered row leaves play; in `target` mode rules predict one class and only covered positives leave. The search stops
 * at the first depth that does not improve on the best rule.
 *
 * Stands in for a missing engine function (OMAI_ENGINE_GAPS.md ST-2): omai `coveringAlgorithm` steps one rule at a
 * time and records no beam, no per-depth best and no active rows (wanted: `coveringAlgorithm(data, { trace: 'beam' })`
 * with `state.active` and `state.event` grow / accept / remove / stop).
 */
import { likelihoodRatio } from 'omai-engine/rules'
import type { Interval } from './rule-figures'
import { andMask, applyClassRules, conditionsKey, coverMask, type RuleRows, simplifyRule } from './rule-conditions'
import { ruleQuality, type RuleMeasure, type RuleMeasureOptions } from './rule-measures'

/** Options of `sequentialCovering`. */
export type CoveringOptions = {
  /** `ordered` (a decision list, default) or `target` (rules for the class `target` only). */
  mode?: 'ordered' | 'target'
  /** The class of `target` mode (default 1). */
  target?: number
  /** The measure that ranks candidates (default `laplace`). */
  measure?: RuleMeasure
  /** The measure's parameters; FOIL gain's parent is always the rule being extended. */
  measureOptions?: RuleMeasureOptions
  /** Rules kept per depth (default 3). */
  beam?: number
  /** At most this many conditions per rule (default 3). */
  maxConditions?: number
  /** A rule covers at least this many rows in play (default 2). */
  minSupport?: number
  /** At most this many rules (default 10). */
  maxRules?: number
  /** CN2's significance threshold on the likelihood ratio (default 0, off). */
  significance?: number
}

/** A candidate rule scored on the rows in play. */
export type CandidateRule = {
  conditions: Interval[]
  /** The majority class of its covered rows (ordered) or the target. */
  label: number
  /** Covered rows in play of the rule's class, and of the others. */
  p: number
  n: number
  /** Covered rows in play per class. */
  counts: number[]
  score: number
}

/** A learned rule with the rows in play it covered. */
export type CoveredRule = CandidateRule & { covered: Uint8Array }

/** One step of the trace; `active` marks the rows in play before the step's removal. */
export type CoveringStep =
  | {
      kind: 'grow'
      rule: number
      depth: number
      best: CandidateRule
      covered: Uint8Array
      beam: CandidateRule[]
      active: Uint8Array
    }
  | { kind: 'accept'; rule: number; best: CandidateRule; covered: Uint8Array; active: Uint8Array }
  | { kind: 'remove'; rule: number; removed: number; active: Uint8Array }
  | { kind: 'stop'; reason: string; defaultLabel: number; active: Uint8Array }

/** The rules in order, the default class, the class count and every step. */
export type CoveringResult = { rules: CoveredRule[]; defaultLabel: number; classes: number; trace: CoveringStep[] }

const sum = (v: readonly number[]) => v.reduce((a, b) => a + b, 0)

/** Scores closer than this are ties (omai's formulas round differently from the exact ratios of counts). */
const TIE = 1e-12

/** `a - b`, with near-equal scores read as equal. */
const diff = (a: number, b: number) => (Math.abs(a - b) <= TIE ? 0 : a - b)

/** Learn rules by sequential covering with a beam search per rule (see the module comment). */
export function sequentialCovering(
  rows: RuleRows,
  y: ArrayLike<number>,
  conditions: readonly Interval[],
  options: CoveringOptions = {},
): CoveringResult {
  const nRows = rows.length
  let K = 2
  for (let i = 0; i < nRows; i++) K = Math.max(K, y[i] + 1)
  const mode = options.mode ?? 'ordered'
  const target = options.target ?? 1
  const measure = options.measure ?? 'laplace'
  const beamWidth = Math.max(1, options.beam ?? 3)
  const maxConditions = options.maxConditions ?? 3
  const minSupport = Math.max(1, options.minSupport ?? 2)
  const maxRules = options.maxRules ?? 10
  const significance = options.significance ?? 0
  const masks = conditions.map((c) => coverMask(rows, [c]))
  const active = new Uint8Array(nRows).fill(1)
  const rules: CoveredRule[] = []
  const trace: CoveringStep[] = []

  const classCounts = (mask: Uint8Array) => {
    const c = new Array<number>(K).fill(0)
    for (let i = 0; i < nRows; i++) if (mask[i] && active[i]) c[y[i]]++
    return c
  }
  const score = (
    conds: Interval[],
    mask: Uint8Array,
    tot: number[],
    parent: { p: number; n: number } | undefined,
  ): CandidateRule => {
    const c = classCounts(mask)
    const label = mode === 'target' ? target : c.indexOf(Math.max(...c))
    const p = c[label]
    const n = sum(c) - p
    const P = tot[label]
    const N = sum(tot) - P
    const opts: RuleMeasureOptions = { classes: K, ...options.measureOptions }
    if (measure === 'foil-gain' && parent) opts.parent = parent
    return { conditions: conds, label, p, n, counts: c, score: ruleQuality(measure, { p, n, P, N }, opts) }
  }
  const remaining = () => {
    let a = 0
    let pos = 0
    for (let i = 0; i < nRows; i++)
      if (active[i]) {
        a++
        if (y[i] === target) pos++
      }
    return mode === 'target' ? pos : a
  }

  let reason = 'rule limit reached'
  while (rules.length < maxRules) {
    if (remaining() < minSupport) {
      reason = mode === 'target' ? 'too few positives left' : 'too few rows left'
      break
    }
    const tot = classCounts(active)
    const all = new Uint8Array(nRows).fill(1)
    const empty = score([], all, tot, undefined)
    let best: { cand: CandidateRule; mask: Uint8Array } | null = null
    let beam: { cand: CandidateRule; mask: Uint8Array }[] = [{ cand: empty, mask: all }]
    const ruleIndex = rules.length
    for (let depth = 1; depth <= maxConditions; depth++) {
      const seen = new Set<string>()
      const next: { cand: CandidateRule; mask: Uint8Array }[] = []
      for (const b of beam) {
        conditions.forEach((cond, j) => {
          const conds = simplifyRule([...b.cand.conditions, cond])
          const k = conditionsKey(conds)
          if (conds.length === b.cand.conditions.length && k === conditionsKey(b.cand.conditions)) return
          if (seen.has(k)) return
          seen.add(k)
          if (conds.some((c) => !(c.lower < c.upper))) return
          const mask = andMask(b.mask, masks[j])
          const cand = score(conds, mask, tot, { p: b.cand.p, n: b.cand.n })
          if (cand.p + cand.n < minSupport) return
          if (mode === 'target' && cand.p === 0) return
          next.push({ cand, mask })
        })
      }
      if (next.length === 0) break
      next.sort(
        (a, b) =>
          diff(b.cand.score, a.cand.score) ||
          b.cand.p + b.cand.n - (a.cand.p + a.cand.n) ||
          a.cand.conditions.length - b.cand.conditions.length,
      )
      beam = next.slice(0, beamWidth)
      let improved = false
      for (const b of beam) {
        const P = tot[b.cand.label]
        const N = sum(tot) - P
        const passes = significance <= 0 || likelihoodRatio([b.cand.p, b.cand.n], [P, N]) > significance
        if (passes && (!best || diff(b.cand.score, best.cand.score) > 0)) {
          best = b
          improved = true
        }
      }
      trace.push({
        kind: 'grow',
        rule: ruleIndex,
        depth,
        best: beam[0].cand,
        covered: andMask(beam[0].mask, active),
        beam: beam.map((b) => b.cand),
        active: active.slice(),
      })
      if (!improved) break
    }
    const baseline = measure === 'foil-gain' || measure === 'wracc' ? 0 : empty.score
    if (!best || !(diff(best.cand.score, baseline) > 0)) {
      reason = 'no rule beats the empty rule'
      break
    }
    const covered = andMask(best.mask, active)
    rules.push({ ...best.cand, covered })
    trace.push({ kind: 'accept', rule: ruleIndex, best: best.cand, covered, active: active.slice() })
    let removed = 0
    for (let i = 0; i < nRows; i++) {
      if (!covered[i]) continue
      if (mode === 'target' && y[i] !== target) continue
      active[i] = 0
      removed++
    }
    trace.push({ kind: 'remove', rule: ruleIndex, removed, active: active.slice() })
  }
  const left = classCounts(active)
  let defaultLabel: number
  if (sum(left) > 0) defaultLabel = left.indexOf(Math.max(...left))
  else {
    const c = new Array<number>(K).fill(0)
    for (let i = 0; i < y.length; i++) c[y[i]]++
    defaultLabel = c.indexOf(Math.max(...c))
  }
  trace.push({ kind: 'stop', reason, defaultLabel, active: active.slice() })
  return { rules, defaultLabel, classes: K, trace }
}

/** The learned rules applied as a decision list. */
export function applyCoveringRules(result: CoveringResult, rows: RuleRows): Int32Array {
  return applyClassRules(result.rules, result.defaultLabel, rows)
}
