/**
 * Conjunctions of attribute tests, the hypothesis language of classical concept learning: the whole lattice for a small
 * attribute space, its Hasse diagram, and the two directions a learner searches it (top-down by specialisation,
 * bottom-up by least general generalisation).
 *
 * Mitchell (1982), "Generalization as search"; Mitchell (1997), "Machine Learning", ch. 2; De Raedt (2008), "Logical
 * and Relational Learning", ch. 3. Hypotheses are omai-engine's version-space hypotheses: per attribute a required value,
 * `'?'` (any value) or `null` (matches nothing). Every hypothesis with a `null` covers nothing; the lattice holds one of
 * them, all `null`, as its bottom ⊥, so attributes with $k_i$ values give $1 + \prod_i (k_i + 1)$ conjunctions.
 * Coverage and the generality order are omai-engine's `coversInstance` and `moreGeneral`, and the bottom-up search is
 * its `findSAlgorithm` stepped with `iterate`. Enumeration is exhaustive, for teaching sizes.
 *
 * Stands in for the lattice of conjunctions over a small attribute space, its Hasse diagram and a greedy top-down
 * search, which omai-engine does not have yet (ST-1 in OMAI_ENGINE_GAPS.md): omai-engine has the version-space
 * hypotheses, their order and Find-S but no enumeration of the lattice or refinement operator. The figures keep this
 * code, carried over unchanged in behaviour from the site's previous compute library, until the engine has it.
 */
import {
  coversInstance,
  findSAlgorithm,
  type Hypothesis,
  type LabelledExample,
  moreGeneral,
} from 'omai-engine/logic/ilp'
import { iterate } from 'omai-engine/trace'

/** The attributes: their names and, for each, the names of its values. */
export interface AttributeSpace {
  readonly names: readonly string[]
  readonly values: readonly (readonly string[])[]
}

/** The hypothesis that tests nothing, $\langle ?, \dots, ? \rangle$ (⊤). */
export const mostGeneral = (space: AttributeSpace): Hypothesis => space.names.map(() => '?')

/** The hypothesis that covers nothing (⊥), as Find-S starts from it: `null` for every attribute. */
export const leastGeneral = (space: AttributeSpace): Hypothesis => space.names.map(() => null)

/** True for a hypothesis that covers nothing (some attribute is `null`). */
export const coversNothing = (h: Hypothesis): boolean => h.some((c) => c === null)

/**
 * Every instance of the space, the last attribute varying fastest.
 *
 * @param space - The attributes.
 * @returns The $\prod_i k_i$ instances, as value names.
 */
export function allInstances(space: AttributeSpace): string[][] {
  let out: string[][] = [[]]
  for (const vals of space.values) out = out.flatMap((p) => vals.map((v) => [...p, v]))
  return out
}

/**
 * Every conjunction, from the most general down: by number of tested attributes, then by value (`'?'` first), with ⊥
 * last.
 *
 * @param space - The attributes.
 * @returns The $1 + \prod_i (k_i + 1)$ conjunctions.
 */
export function allConjunctions(space: AttributeSpace): Hypothesis[] {
  let out: string[][] = [[]]
  for (const vals of space.values) out = out.flatMap((p) => ['?', ...vals].map((v) => [...p, v]))
  const tested = (h: readonly string[]) => h.filter((v) => v !== '?').length
  const sorted = out
    .map((h, k) => ({ h, k }))
    .sort((a, b) => tested(a.h) - tested(b.h) || a.k - b.k)
    .map((e) => e.h)
  return [...sorted, leastGeneral(space)]
}

/**
 * True when the two hypotheses are the same, each at least as general as the other (omai-engine's `moreGeneral` both
 * ways).
 */
export const sameConjunction = (a: Hypothesis, b: Hypothesis): boolean => moreGeneral(a, b) && moreGeneral(b, a)

/**
 * The level of a hypothesis in the Hasse diagram: the number of attributes it tests, 0 at ⊤; ⊥ is one below the
 * hypotheses that test every attribute.
 *
 * @param h - The hypothesis.
 * @returns Its level.
 */
export function conjunctionLevel(h: Hypothesis): number {
  return coversNothing(h) ? h.length + 1 : h.filter((v) => v !== '?').length
}

/**
 * The downward refinement operator $\rho_\downarrow$: the hypotheses one step more specific than `h`, each with one
 * `'?'` set to a value. A hypothesis that tests every attribute refines to ⊥; ⊥ has no refinements.
 *
 * @param h - The hypothesis to refine.
 * @param space - The attributes, for their values.
 * @returns The one-step specialisations, attribute by attribute and value by value.
 */
export function specialisations(h: Hypothesis, space: AttributeSpace): Hypothesis[] {
  if (coversNothing(h)) return []
  const out: Hypothesis[] = []
  h.forEach((v, i) => {
    if (v === '?') space.values[i].forEach((value) => out.push(h.map((w, j) => (j === i ? value : w))))
  })
  return out.length ? out : [leastGeneral(space)]
}

/**
 * The edges of the Hasse diagram among `hypotheses`: pairs $(i, j)$ with `hypotheses[j]` a one-step specialisation
 * of `hypotheses[i]`.
 *
 * @param hypotheses - The hypotheses, as `allConjunctions` lists them or any subset.
 * @param space - The attributes.
 * @returns The edges as index pairs, the more general first.
 */
export function hasseEdges(hypotheses: readonly Hypothesis[], space: AttributeSpace): [number, number][] {
  const key = (h: Hypothesis) => (coversNothing(h) ? '⊥' : h.join(','))
  const index = new Map(hypotheses.map((h, i) => [key(h), i]))
  const edges: [number, number][] = []
  hypotheses.forEach((h, i) => {
    for (const s of specialisations(h, space)) {
      const j = index.get(key(s))
      if (j !== undefined) edges.push([i, j])
    }
  })
  return edges
}

/**
 * The positive and negative examples (by index) a hypothesis covers, by omai-engine's `coversInstance`.
 *
 * @param h - The hypothesis.
 * @param examples - The labelled examples.
 * @returns The indices of the covered positives and of the covered negatives, in order.
 */
export function conjunctionCoverage(
  h: Hypothesis,
  examples: readonly LabelledExample[],
): { positives: number[]; negatives: number[] } {
  const positives: number[] = []
  const negatives: number[] = []
  examples.forEach((e, i) => {
    if (coversInstance(h, e.values)) (e.positive ? positives : negatives).push(i)
  })
  return { positives, negatives }
}

/** True when the hypothesis covers every positive and no negative example. */
export const consistent = (h: Hypothesis, examples: readonly LabelledExample[]): boolean =>
  examples.every((e) => coversInstance(h, e.values) === e.positive)

/** A refinement scored by `topDownSearch`: the positives `p` and negatives `n` it covers and its score. */
export interface ScoredRefinement {
  readonly hypothesis: Hypothesis
  readonly p: number
  readonly n: number
  readonly score: number
}

/** One state of a search: the hypothesis, the examples it covers, and the candidates considered to reach the next. */
export interface SearchStep {
  readonly hypothesis: Hypothesis
  /** The positive and negative examples it covers (indices into the examples). */
  readonly positives: readonly number[]
  readonly negatives: readonly number[]
  /** The refinements scored at this state (top-down only; empty at the last state). */
  readonly candidates: readonly ScoredRefinement[]
  /** The example that caused this step (bottom-up only), or null. */
  readonly example: number | null
  /** What the step did, in words. */
  readonly note: string
}

/**
 * Greedy general-to-specific search: from ⊤, take the one-step specialisation with the best score $p - n$ (ties to
 * more positives, then to the first refinement) until no negative is covered, no refinement keeps a positive, or one
 * step per attribute has been taken. The hill-climbing step of rule growers such as CN2 and FOIL with a simpler score.
 *
 * @param space - The attributes.
 * @param examples - The labelled examples.
 * @returns The states visited, from ⊤ to the hypothesis returned (the last state).
 */
export function topDownSearch(space: AttributeSpace, examples: readonly LabelledExample[]): SearchStep[] {
  const maxSteps = space.names.length
  let h = mostGeneral(space)
  const steps: SearchStep[] = []
  for (let k = 0; ; k++) {
    const cov = conjunctionCoverage(h, examples)
    if (cov.negatives.length === 0) {
      const note = `covers ${cov.positives.length} positives and no negative: stop`
      steps.push({ hypothesis: h, ...cov, candidates: [], example: null, note })
      return steps
    }
    if (k >= maxSteps) {
      steps.push({ hypothesis: h, ...cov, candidates: [], example: null, note: 'step limit reached' })
      return steps
    }
    const candidates = specialisations(h, space)
      .map((r) => {
        const c = conjunctionCoverage(r, examples)
        return {
          hypothesis: r,
          p: c.positives.length,
          n: c.negatives.length,
          score: c.positives.length - c.negatives.length,
        }
      })
      .filter((c) => c.p > 0)
    if (candidates.length === 0) {
      const note = 'every refinement loses all positives: stop'
      steps.push({ hypothesis: h, ...cov, candidates: [], example: null, note })
      return steps
    }
    const best = candidates.reduce((a, b) => (b.score > a.score || (b.score === a.score && b.p > a.p) ? b : a))
    const negs = cov.negatives.length
    steps.push({
      hypothesis: h,
      ...cov,
      candidates,
      example: null,
      note: `covers ${negs} negative${negs === 1 ? '' : 's'}: specialise to the best of ${candidates.length} refinements`,
    })
    h = best.hypothesis
  }
}

/**
 * Bottom-up search by least general generalisation: Find-S (omai-engine's `findSAlgorithm`, one example per step) from
 * ⊥, generalising just enough to cover each positive example in turn. Negatives do not move it.
 *
 * @param space - The attributes, for ⊥.
 * @param examples - The labelled examples; positives are taken in order.
 * @returns The states: ⊥, then one per positive example that changed the hypothesis.
 */
export function bottomUpSearch(space: AttributeSpace, examples: readonly LabelledExample[]): SearchStep[] {
  const start = leastGeneral(space)
  const steps: SearchStep[] = [
    {
      hypothesis: start,
      positives: [],
      negatives: [],
      candidates: [],
      example: null,
      note: 'start from the empty hypothesis',
    },
  ]
  if (examples.length === 0) return steps
  let h: Hypothesis = start
  for (const { t, state } of iterate(findSAlgorithm(examples), { maxSteps: examples.length })) {
    if (t === 0 || sameConjunction(state.hypothesis, h)) continue
    h = state.hypothesis
    steps.push({
      hypothesis: h,
      ...conjunctionCoverage(h, examples),
      candidates: [],
      example: t - 1,
      note: `generalise just enough to cover positive example ${t}`,
    })
  }
  return steps
}
