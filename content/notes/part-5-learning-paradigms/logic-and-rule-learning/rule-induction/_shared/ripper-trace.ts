/**
 * RIPPER (Cohen 1995) with its description length as Weka's JRip encodes it, recorded phase by phase for a figure to
 * step through: each rule grown on a random growing set by FOIL gain (omai `foilGain`), pruned on the pruning set by
 * `(p − n)/(p + n)`, accepted or rejected (50% pruning error, or a description length more than `slack` bits over the
 * smallest), rules deleted last first while that shortens the description, then `optimisations` passes that weigh
 * each rule against a regrown replacement and a revision. Classes are learned from the least frequent; the most
 * frequent is the default. Splits are omai `permutation`s of the rows in play (not stratified), one key per split.
 *
 * Description length in bits: a rule of `k` of `c` candidate conditions costs `½ (‖k‖ + S(c, k, k/c))` with
 * `S(t, k, p) = −k log₂ p − (t − k) log₂(1 − p)`; the exceptions of a set covering `C` rows with `fp` false positives
 * and leaving `U` with `fn` false negatives cost `log₂(C + U + 1) + S(C, fp, ·) + S(U, fn, ·)`, as the note states.
 *
 * Stands in for missing engine functions (OMAI_ENGINE_GAPS.md ST-2): omai `ripperAlgorithm` steps one rule at a time
 * with no grow, prune, accept, delete or optimise sub-steps and no split, and its `ruleSetDescriptionLength` uses a
 * different code (log* lengths and binomial coefficients) from the JRip code the note works through.
 */
import { foilGain } from 'omai-engine/logic/ilp'
import { foldIn, type Key, permutation } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import type { Interval } from './rule-figures'
import { andMask, applyClassRules, type ClassRule, coverMask, type RuleRows } from './rule-conditions'
import { ruleQuality } from './rule-measures'

/** Options of `ripper`. */
export type RipperOptions = {
  /** Share of the rows in play used for growing (default 2/3). */
  growFraction?: number
  /** At most this many conditions per rule (default 6). */
  maxConditions?: number
  /** Stop when the description length exceeds the smallest so far by this many bits (default 64). */
  slack?: number
  /** Optimisation passes k of RIPPERk (default 1; 0 is IREP* alone). */
  optimisations?: number
  /** The class to learn rules for in a two-class problem (default the less frequent). */
  positive?: number
}

/** One step of the trace of one class's rule set; masks run over all rows (split: 1 grow, 2 prune, 0 out of play). */
export type RipperStep =
  | {
      phase: 'grow'
      label: number
      rule: number
      conditions: Interval[]
      split: Uint8Array
      grow: { p: number; n: number }
      prune: { p: number; n: number }
    }
  | {
      phase: 'prune'
      label: number
      rule: number
      /** The grown rule and its non-empty prefixes, longest first, with pruning-set counts and value. */
      candidates: { conditions: Interval[]; p: number; n: number; value: number }[]
      kept: number
      split: Uint8Array
    }
  | {
      phase: 'accept' | 'reject'
      label: number
      rule: number
      conditions: Interval[]
      dl: number
      minDl: number
      active: Uint8Array
      reason?: string
    }
  | { phase: 'delete'; label: number; conditions: Interval[]; dl: number }
  | {
      phase: 'optimise'
      label: number
      rule: number
      original: Interval[]
      replacement: Interval[]
      revision: Interval[]
      dls: { original: number; replacement: number; revision: number }
      chosen: 'original' | 'replacement' | 'revision'
    }
  | { phase: 'done'; label: number; rules: Interval[][]; dl: number }

/** The ordered rules, the default class and every phase. */
export type RipperResult = { rules: ClassRule[]; defaultLabel: number; trace: RipperStep[] }

// Key tags of the splits.
const CLASS = 1
const BUILD = 2
const OPTIMISE = 3
const SPLIT = 4

/** `S(t, k, p)`, the bits to name `k` of `t` items at rate `p` (0 log 0 = 0). */
function subsetBits(t: number, k: number, p: number): number {
  const a = k > 0 ? -k * Math.log2(p) : 0
  const b = t - k > 0 ? -(t - k) * Math.log2(1 - p) : 0
  return a + b
}

/** The bits of a rule of `k` of `c` conditions, halved as in JRip. */
function ruleBits(k: number, c: number): number {
  if (k === 0) return 0
  let bits = Math.log2(k)
  if (k > 1) bits += 2 * Math.log2(bits)
  return 0.5 * (bits + subsetBits(c, k, k / c))
}

/** The bits of the exceptions of a rule set covering `C` rows (`fp` wrong) and leaving `U` (`fn` wrong). */
function exceptionBits(C: number, U: number, fp: number, fn: number): number {
  const e = fp + fn
  const total = Math.log2(C + U + 1)
  if (C > U) return total + subsetBits(C, fp, e / (2 * C)) + (U > 0 ? subsetBits(U, fn, fn / U) : 0)
  return total + (C > 0 ? subsetBits(C, fp, fp / C) : 0) + subsetBits(U, fn, U > 0 ? e / (2 * U) : 0)
}

/** The description length of a two-class rule set on the rows in play: rule bits plus exception bits. */
export function ripperDescriptionLength(
  rules: readonly (readonly Interval[])[],
  rows: RuleRows,
  positive: ArrayLike<boolean>,
  inPlay: Uint8Array | undefined,
  candidates: number,
): number {
  const masks = rules.map((r) => coverMask(rows, r))
  let C = 0
  let U = 0
  let fp = 0
  let fn = 0
  for (let i = 0; i < rows.length; i++) {
    if (inPlay && !inPlay[i]) continue
    if (masks.some((m) => m[i])) {
      C++
      if (!positive[i]) fp++
    } else {
      U++
      if (positive[i]) fn++
    }
  }
  return rules.reduce((a, r) => a + ruleBits(r.length, candidates), 0) + exceptionBits(C, U, fp, fn)
}

/** What the phases of one class share. */
type Ctx = {
  rows: RuleRows
  positive: boolean[]
  conditions: readonly Interval[]
  masks: Uint8Array[]
  maxConditions: number
  label: number
  trace: RipperStep[]
}

/** RIPPERk (see the module comment), class by class from the least frequent; `key` seeds every split. */
export function ripper(
  rows: RuleRows,
  y: ArrayLike<number>,
  conditions: readonly Interval[],
  key: Key,
  options: RipperOptions = {},
): RipperResult {
  const n = rows.length
  let K = 2
  for (let i = 0; i < n; i++) K = Math.max(K, y[i] + 1)
  const freq = new Array<number>(K).fill(0)
  for (let i = 0; i < n; i++) freq[y[i]]++
  let order = Array.from({ length: K }, (_, k) => k).sort((a, b) => freq[a] - freq[b] || a - b)
  if (K === 2 && options.positive !== undefined) order = [options.positive, 1 - options.positive]
  const masks = conditions.map((c) => coverMask(rows, [c]))
  const inPlay = new Uint8Array(n).fill(1)
  const rules: ClassRule[] = []
  const trace: RipperStep[] = []
  for (let k = 0; k < order.length - 1; k++) {
    const label = order[k]
    const positive = Array.from({ length: n }, (_, i) => y[i] === label)
    const ctx: Ctx = { rows, positive, conditions, masks, maxConditions: options.maxConditions ?? 6, label, trace }
    const set = learnClass(ctx, inPlay.slice(), foldIn(foldIn(key, CLASS), label), options)
    for (const r of set) rules.push({ conditions: r, label })
    const cover = set.map((r) => coverMask(rows, r))
    for (let i = 0; i < n; i++) if (cover.some((m) => m[i])) inPlay[i] = 0
  }
  return { rules, defaultLabel: order[order.length - 1], trace }
}

/** RIPPER's ordered rules applied to rows. */
export function applyRipper(result: RipperResult, rows: RuleRows): Int32Array {
  return applyClassRules(result.rules, result.defaultLabel, rows)
}

/** The rule set of one class: IREP*, deletion by description length, then the optimisation passes. */
function learnClass(ctx: Ctx, problem: Uint8Array, key: Key, options: RipperOptions): Interval[][] {
  const { rows, positive, label, trace } = ctx
  const growFraction = options.growFraction ?? 2 / 3
  const slack = options.slack ?? 64
  const c = ctx.conditions.length
  const dl = (rs: readonly Interval[][]) => ripperDescriptionLength(rs, rows, positive, problem, c)
  let set = irepStar(ctx, [], problem.slice(), foldIn(key, BUILD), growFraction, slack, dl)
  set = deleteByDl(ctx, set, dl)
  const passes = options.optimisations ?? 1
  for (let pass = 0; pass < passes; pass++) {
    const ps = foldIn(foldIn(key, OPTIMISE), pass)
    for (let i = 0; i < set.length; i++) {
      const split = splitRows(problem, growFraction, foldIn(foldIn(ps, SPLIT), i))
      // Grow on the growing rows the rules before R_i leave (those rules decide the rest).
      const before = set.slice(0, i).map((r) => coverMask(rows, r))
      const growRows = new Uint8Array(rows.length)
      for (let j = 0; j < rows.length; j++) if (split[j] === 1 && !before.some((m) => m[j])) growRows[j] = 1
      const others = set.filter((_, j) => j !== i)
      const replacement = pruneForRuleSet(ctx, grow(ctx, [], growRows), others, split)
      const revision = pruneForRuleSet(ctx, grow(ctx, set[i], growRows), others, split)
      const variants = { original: set[i], replacement, revision }
      const dls = {
        original: dl(set),
        replacement: dl(set.map((r, j) => (j === i ? replacement : r))),
        revision: dl(set.map((r, j) => (j === i ? revision : r))),
      }
      const chosen = (['original', 'replacement', 'revision'] as const).reduce((a, b) => (dls[b] < dls[a] ? b : a))
      trace.push({ phase: 'optimise', label, rule: i, original: set[i], replacement, revision, dls, chosen })
      set = set.map((r, j) => (j === i ? variants[chosen] : r))
    }
    // Cover the positives the optimised set leaves uncovered.
    const left = problem.slice()
    const cover = set.map((r) => coverMask(rows, r))
    for (let j = 0; j < rows.length; j++) if (cover.some((m) => m[j])) left[j] = 0
    set = irepStar(ctx, set, left, foldIn(ps, BUILD), growFraction, slack, dl)
    set = deleteByDl(ctx, set, dl)
  }
  trace.push({ phase: 'done', label, rules: set, dl: dl(set) })
  return set
}

/** IREP*: add grown and pruned rules while positives remain and the description length stays within `slack`. */
function irepStar(
  ctx: Ctx,
  start: Interval[][],
  active: Uint8Array,
  key: Key,
  growFraction: number,
  slack: number,
  dl: (rs: readonly Interval[][]) => number,
): Interval[][] {
  const set = start.slice()
  let minDl = dl(set)
  for (let r = 0; r < 100; r++) {
    let pos = 0
    for (let i = 0; i < active.length; i++) if (active[i] && ctx.positive[i]) pos++
    if (pos === 0) break
    const split = splitRows(active, growFraction, foldIn(foldIn(key, SPLIT), r))
    const growRows = split.map((v) => (v === 1 ? 1 : 0))
    const pruneRows = split.map((v) => (v === 2 ? 1 : 0))
    const index = set.length
    const grown = grow(ctx, [], growRows, (conds) =>
      ctx.trace.push({
        phase: 'grow',
        label: ctx.label,
        rule: index,
        conditions: conds,
        split,
        grow: counts(ctx, coverMask(ctx.rows, conds), growRows),
        prune: counts(ctx, coverMask(ctx.rows, conds), pruneRows),
      }),
    )
    if (grown.length === 0) {
      ctx.trace.push({
        phase: 'reject',
        label: ctx.label,
        rule: index,
        conditions: grown,
        dl: dl(set),
        minDl,
        active: active.slice(),
        reason: 'no condition has positive gain',
      })
      break
    }
    const candidates = prefixes(grown)
      .filter((q) => q.length > 0)
      .map((conditions) => {
        const c = counts(ctx, coverMask(ctx.rows, conditions), pruneRows)
        return { conditions, ...c, value: ruleQuality('ripper-prune', { ...c, P: 0, N: 0 }) }
      })
    let kept = 0
    candidates.forEach((cand, k) => {
      if (cand.value >= candidates[kept].value) kept = k
    })
    ctx.trace.push({ phase: 'prune', label: ctx.label, rule: index, candidates, kept, split })
    const rule = candidates[kept].conditions
    const pc = candidates[kept]
    const errorRate = pc.p + pc.n > 0 ? pc.n / (pc.p + pc.n) : 1
    if (errorRate >= 0.5) {
      ctx.trace.push({
        phase: 'reject',
        label: ctx.label,
        rule: index,
        conditions: rule,
        dl: dl(set),
        minDl,
        active: active.slice(),
        reason: 'error rate on the pruning set ≥ 50%',
      })
      break
    }
    set.push(rule)
    const value = dl(set)
    const cover = coverMask(ctx.rows, rule)
    for (let i = 0; i < active.length; i++) if (cover[i]) active[i] = 0
    const over = value > minDl + slack
    minDl = Math.min(minDl, value)
    ctx.trace.push({
      phase: 'accept',
      label: ctx.label,
      rule: index,
      conditions: rule,
      dl: value,
      minDl,
      active: active.slice(),
      ...(over ? { reason: `DL exceeds the smallest by more than ${slack} bits` } : {}),
    })
    if (over) break
  }
  return set
}

/** Delete rules, last first, while a deletion lowers the description length; each deletion is traced. */
function deleteByDl(ctx: Ctx, set: Interval[][], dl: (rs: readonly Interval[][]) => number): Interval[][] {
  let out = set.slice()
  for (let i = out.length - 1; i >= 0; i--) {
    const without = out.filter((_, j) => j !== i)
    const value = dl(without)
    if (value < dl(out)) {
      ctx.trace.push({ phase: 'delete', label: ctx.label, conditions: out[i], dl: value })
      out = without
    }
  }
  return out
}

/** Grow a rule from `start` on the marked rows by FOIL gain until it covers no negative or nothing gains. */
function grow(ctx: Ctx, start: readonly Interval[], rowsIn: Uint8Array, onStep?: (c: Interval[]) => void): Interval[] {
  let conds = start.slice()
  let mask = andMask(coverMask(ctx.rows, conds), rowsIn)
  let cur = counts(ctx, mask, rowsIn)
  if (onStep && conds.length === 0) onStep(conds)
  while (cur.n > 0 && conds.length < ctx.maxConditions) {
    let best = -1
    let bestGain = 0
    let bestMask: Uint8Array | null = null
    let bestConds: Interval[] = conds
    ctx.conditions.forEach((c, j) => {
      // Conditions keep the order they were added in, so pruning can delete a final sequence of them.
      const m = andMask(mask, ctx.masks[j])
      const k = counts(ctx, m, rowsIn)
      if (k.p === cur.p && k.n === cur.n) return
      const gain = foilGain(cur.p, cur.n, k.p, k.n, k.p)
      if (gain > bestGain + 1e-12) {
        best = j
        bestGain = gain
        bestMask = m
        bestConds = [...conds, c]
      }
    })
    if (best < 0 || !bestMask) break
    conds = bestConds
    mask = bestMask
    cur = counts(ctx, mask, rowsIn)
    onStep?.(conds)
  }
  return conds
}

/** Of a grown rule's non-empty prefixes, the one that makes the whole set most accurate on the pruning rows. */
function pruneForRuleSet(ctx: Ctx, grown: Interval[], others: Interval[][], split: Uint8Array): Interval[] {
  const otherMasks = others.map((r) => coverMask(ctx.rows, r))
  let best = grown
  let bestAcc = -1
  for (const cand of prefixes(grown)) {
    if (cand.length === 0) continue
    const m = coverMask(ctx.rows, cand)
    let right = 0
    let total = 0
    for (let i = 0; i < ctx.rows.length; i++) {
      if (split[i] !== 2) continue
      total++
      const predicted = m[i] || otherMasks.some((o) => o[i])
      if (Boolean(predicted) === ctx.positive[i]) right++
    }
    const acc = total > 0 ? right / total : 0
    if (acc >= bestAcc) {
      bestAcc = acc
      best = cand
    }
  }
  return best
}

/** The rule and its prefixes, longest first. */
function prefixes(rule: readonly Interval[]): Interval[][] {
  const out: Interval[][] = []
  for (let k = rule.length; k >= 0; k--) out.push(rule.slice(0, k))
  return out
}

/** The positives and negatives a mask covers among the marked rows. */
function counts(ctx: Ctx, mask: Uint8Array, rowsIn: Uint8Array): { p: number; n: number } {
  let p = 0
  let n = 0
  for (let i = 0; i < mask.length; i++) {
    if (!rowsIn[i] || !mask[i]) continue
    if (ctx.positive[i]) p++
    else n++
  }
  return { p, n }
}

/** A random split of the marked rows (omai `permutation`): 1 growing, 2 pruning, 0 out of play. */
function splitRows(active: Uint8Array, growFraction: number, key: Key): Uint8Array {
  const idx: number[] = []
  for (let i = 0; i < active.length; i++) if (active[i]) idx.push(i)
  const order = toFlat(permutation(key, idx.length))
  const out = new Uint8Array(active.length)
  const g = Math.round(growFraction * idx.length)
  for (let k = 0; k < idx.length; k++) out[idx[order[k]]] = k < g ? 1 : 2
  return out
}
