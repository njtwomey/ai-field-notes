/**
 * The search run behind the subgroup pages: omai-engine's refinement searches (`refinementBeamSearchAlgorithm`,
 * `refinementBestFirstAlgorithm`, `refinementExhaustiveAlgorithm`) over the selector language, stepped with
 * `iterate`, and a history of every description they visit. omai-engine's refinement state keeps only counts and the top
 * k, so the history is composed here: the refinement problem handed to the engine logs each evaluation (a visit, with
 * its quality and optimistic estimate) and each refinement (an expansion), and each step's pruned count tells which
 * waiting description was discarded. A per-visit search history in the engine is recorded as an engine gap.
 */
import {
  redundancyFilter,
  refinementBeamSearchAlgorithm,
  refinementBestFirstAlgorithm,
  refinementExhaustiveAlgorithm,
  type RefinementProblem,
  type RefinementState,
} from 'omai-engine/search'
import { iterate } from 'omai-engine/trace'
import { useMemo } from 'react'
import type { PlantedPattern } from './data'
import {
  coverCount,
  coverJaccard,
  descriptionKey,
  formatDescription,
  selectorKey,
  type Description,
  type SelectorLanguage,
} from './language'
import type { QualityMeasure } from './measures'

export const f3 = (v: number) => (Number.isFinite(v) ? Number(v.toPrecision(3)).toString() : v > 0 ? '∞' : '−∞')

/** Steps a run may take (each beam or breadth-first step is a level; the others take one description per step). */
const MAX_STEPS = 6000
/** Descriptions a run may evaluate. */
const MAX_NODES = 12000

export type Strategy = 'beam' | 'best-first' | 'depth-first' | 'breadth-first'
export type Redundancy = 'none' | 'cover' | 'description'

/** The search's settings. */
export interface SearchSettings {
  readonly strategy: Strategy
  readonly beamWidth: number
  readonly maxDepth: number
  readonly k: number
  readonly minSupport: number
  /** Branch and bound by the measure's optimistic estimate. */
  readonly prune: boolean
  /** Results filtered by cover overlap (Jaccard ≥ 0.5) or by one description containing another. */
  readonly redundancy: Redundancy
}

/** A description the search evaluated. */
export interface Visit {
  readonly id: number
  /** The visit it refines (−1 for the root). */
  readonly parent: number
  /** Selectors in the description. */
  readonly depth: number
  readonly node: Description
  readonly quality: number
  /** The optimistic estimate (NaN without branch and bound). */
  bound: number
  /** What it was when generated: waiting, dropped from the beam, or at the depth limit. */
  born: 'open' | 'dropped' | 'leaf'
}

/** One step of the search. */
export interface Step {
  readonly t: number
  /** Descriptions evaluated in this step. */
  readonly generated: readonly Visit[]
  /** Descriptions refined in this step. */
  readonly expanded: readonly Visit[]
  /** Waiting descriptions pruned in this step (their estimate cannot beat the k-th best). */
  readonly discarded: readonly Visit[]
  /** The top k, best first. */
  readonly results: readonly Visit[]
  readonly threshold: number
  readonly best: number
  readonly evaluated: number
  readonly expansions: number
  readonly pruned: number
}

export type Run = {
  readonly steps: readonly Step[]
  readonly visits: readonly Visit[]
  /** The step at which each visit was generated, refined, or pruned (−1 for never). */
  readonly generatedAt: Int32Array
  readonly expandedAt: Int32Array
  readonly discardedAt: Int32Array
  /** Visits by depth, in id order: a fixed horizontal slot for the tree plot. */
  readonly slot: Float64Array
  readonly maxDepth: number
  /** The finite qualities' and estimates' ranges over the whole run, so axes hold while the run plays. */
  readonly qualityRange: [number, number]
  readonly boundRange: [number, number]
}

/** One description's selectors all appear in the other's. */
const contains = (a: Description, b: Description) => {
  const [small, large] = a.length <= b.length ? [a, b] : [b, a]
  const keys = new Set(large.map(selectorKey))
  return small.every((s) => keys.has(selectorKey(s)))
}

/** Run subgroup discovery to the end with omai-engine's refinement search, keeping every step and every visit. */
export function searchRun(lang: SelectorLanguage, measure: QualityMeasure, o: SearchSettings): Run {
  const visits: Visit[] = []
  const byKey = new Map<string, number>()
  let generatedNow: number[] = []
  let expandedNow: number[] = []
  const maxDepth = o.maxDepth
  const minSupport = Math.max(1, o.minSupport)
  const bound = o.prune && measure.bound ? measure.bound.bind(measure) : undefined
  const problem: RefinementProblem<Description> = {
    root: [],
    refine: (d) => {
      const id = byKey.get(descriptionKey(d))
      if (id !== undefined) expandedNow.push(id)
      return lang.refinements(d)
    },
    quality: (d) => {
      const quality = measure.quality(lang.cover(d))
      const id = visits.length
      const parent = d.length ? (byKey.get(descriptionKey(d.slice(0, -1))) ?? -1) : -1
      visits.push({
        id,
        parent,
        depth: d.length,
        node: d,
        quality,
        bound: Number.NaN,
        born: d.length >= maxDepth ? 'leaf' : 'open',
      })
      byKey.set(descriptionKey(d), id)
      generatedNow.push(id)
      return quality
    },
    ...(bound
      ? {
          optimisticEstimate: (d: Description) => {
            const b = bound(lang.cover(d))
            const v = visits[byKey.get(descriptionKey(d)) ?? -1]
            if (v) v.bound = b
            return b
          },
        }
      : {}),
    isValid: (d) => coverCount(lang.cover(d)) >= minSupport,
    coverage: (d) => lang.cover(d),
    key: descriptionKey,
    label: formatDescription,
  }
  const common = {
    k: o.k,
    maxDepth,
    // Descriptions with no finite quality (too small for the measure) never enter the top k.
    minQuality: -Number.MAX_VALUE,
    maxExpansions: MAX_STEPS,
    ...(o.redundancy === 'cover' ? { maxSimilarity: 0.5 } : {}),
  }
  const width = o.strategy === 'beam' ? o.beamWidth : Number.MAX_SAFE_INTEGER
  const algorithm =
    o.strategy === 'beam' || o.strategy === 'breadth-first'
      ? refinementBeamSearchAlgorithm(problem, { ...common, width })
      : o.strategy === 'best-first'
        ? refinementBestFirstAlgorithm(problem, common)
        : refinementExhaustiveAlgorithm(problem, common)

  const steps: Step[] = []
  const generatedAt: number[] = []
  const expandedAt: number[] = []
  const discardedAt: number[] = []
  // The engine's frontier, mirrored: the depth-first stack and the beam (a level) hold visit ids.
  let stack: number[] = []
  let beam: number[] = []
  const open = new Set<number>()
  let prunedBefore = 0
  for (const { t, state } of iterate(algorithm, { seed: 0, maxSteps: MAX_STEPS })) {
    const s: RefinementState<Description> = state
    const generated = generatedNow
    const expanded = expandedNow
    generatedNow = []
    expandedNow = []
    const discarded: number[] = []
    const prunedNow = s.pruned - prunedBefore
    prunedBefore = s.pruned
    if (t === 0) {
      stack = [...generated]
      beam = [...generated]
    } else if (o.strategy === 'depth-first') {
      // One description popped per step: refined (its children pushed in reverse), pruned, or a leaf.
      const e = stack.pop()
      if (e !== undefined && expanded.includes(e))
        for (let i = generated.length - 1; i >= 0; i--) stack.push(generated[i] ?? -1)
      else if (e !== undefined && prunedNow > 0) discarded.push(e)
    } else if (o.strategy === 'best-first') {
      // Once the best waiting estimate cannot beat the k-th best, everything still waiting is pruned and the search ends.
      if (prunedNow > 0) discarded.push(...open)
    } else {
      // A level: beam members not refined were pruned (or are at the depth limit); the best `width` children are kept.
      for (const e of beam) if (!expanded.includes(e) && (visits[e]?.depth ?? 0) < maxDepth) discarded.push(e)
      const ranked = [...generated].sort((a, b) => (visits[b]?.quality ?? 0) - (visits[a]?.quality ?? 0) || a - b)
      beam = ranked.slice(0, width)
      for (const id of ranked.slice(width)) {
        const v = visits[id]
        if (v) v.born = 'dropped'
      }
    }
    // Steps that change nothing (a leaf popped at the depth limit, the final empty pop) are folded away.
    if (t > 0 && !generated.length && !expanded.length && !discarded.length) continue
    const k = steps.length
    for (const id of generated) {
      generatedAt[id] = k
      if (visits[id]?.born === 'open') open.add(id)
    }
    for (const id of expanded) {
      expandedAt[id] = k
      open.delete(id)
    }
    for (const id of discarded) {
      discardedAt[id] = k
      open.delete(id)
    }
    const top =
      o.redundancy === 'description'
        ? redundancyFilter(s.top, { similarity: (a, b) => (contains(a.pattern, b.pattern) ? 1 : 0), maxSimilarity: 1 })
        : s.top
    const results = top.flatMap((p) => {
      const v = visits[byKey.get(descriptionKey(p.pattern)) ?? -1]
      return v ? [v] : []
    })
    const at = (ids: readonly number[]) => ids.flatMap((id) => (visits[id] ? [visits[id]] : []))
    steps.push({
      t: k,
      generated: at(generated),
      expanded: at(expanded),
      discarded: at(discarded),
      results,
      threshold: s.threshold,
      best: s.top[0]?.quality ?? Number.NEGATIVE_INFINITY,
      evaluated: s.evaluated,
      expansions: s.expanded,
      pruned: s.pruned,
    })
    if (visits.length > MAX_NODES) break
  }
  const n = visits.length
  const fill = (xs: number[]) => Int32Array.from({ length: n }, (_, i) => xs[i] ?? -1)
  const byDepth = new Map<number, number[]>()
  for (const v of visits) byDepth.set(v.depth, [...(byDepth.get(v.depth) ?? []), v.id])
  const slot = new Float64Array(n)
  for (const [depth, ids] of byDepth)
    ids.forEach((id, r) => (slot[id] = depth - 0.42 + (0.84 * (r + 0.5)) / ids.length))
  const span = (xs: number[]): [number, number] => {
    const f = xs.filter(Number.isFinite)
    if (!f.length) return [0, 1]
    const lo = Math.min(...f)
    const hi = Math.max(...f)
    const pad = 0.06 * (hi - lo || 1)
    return [lo - pad, hi + pad]
  }
  return {
    steps,
    visits,
    generatedAt: fill(generatedAt),
    expandedAt: fill(expandedAt),
    discardedAt: fill(discardedAt),
    slot,
    maxDepth,
    qualityRange: span(visits.map((v) => v.quality)),
    boundRange: span(visits.map((v) => v.bound)),
  }
}

/** {@link searchRun}, memoised on the language, the measure and the settings. */
export function useRun(lang: SelectorLanguage, measure: QualityMeasure, settings: SearchSettings): Run {
  const key = JSON.stringify(settings)
  // oxlint-disable-next-line react-hooks/exhaustive-deps -- settings is rebuilt each render; its JSON is the dep
  return useMemo(() => searchRun(lang, measure, settings), [lang, measure, key])
}

/** What a node is at step k: 0 open, 1 expanded, 2 pruned, 3 not refined (dropped from the beam, or a leaf). */
export function fateAt(run: Run, id: number, k: number): 0 | 1 | 2 | 3 {
  const e = run.expandedAt[id] ?? -1
  const d = run.discardedAt[id] ?? -1
  if (e >= 0 && e <= k) return 1
  if (d >= 0 && d <= k) return 2
  return run.visits[id]?.born === 'open' ? 0 : 3
}

type Visible = { ids: number[]; fate: number[] }
export function visibleAt(run: Run, k: number): Visible {
  const ids: number[] = []
  const fate: number[] = []
  for (const v of run.visits) {
    if ((run.generatedAt[v.id] ?? Infinity) <= k && Number.isFinite(v.quality)) {
      ids.push(v.id)
      fate.push(fateAt(run, v.id, k))
    }
  }
  return { ids, fate }
}

/** The planted pattern a cover matches best, with its Jaccard index. */
export function plantedMatch(lang: SelectorLanguage, planted: readonly PlantedPattern[], d: Description) {
  let best = { index: -1, jaccard: 0 }
  planted.forEach((p, i) => {
    const j = coverJaccard(lang.cover(d), lang.cover(p.description))
    if (j > best.jaccard) best = { index: i, jaccard: j }
  })
  return best
}
