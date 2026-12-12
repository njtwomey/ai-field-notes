/**
 * The general-to-specific search of the clauses whose body is a subset of a bottom clause's body (Progol and Aleph),
 * one evaluated clause per step, with the decision taken on each.
 *
 * Muggleton (1995), "Inverse entailment and Progol", New Generation Computing 13, §§5 to 7; Srinivasan, "The Aleph
 * Manual". The bottom clause comes from omai-engine's `bottomClause`. The search is breadth-first by length, each
 * subset reached once: a literal is added only after the last literal added, and only when its input variables occur
 * in the head or an earlier literal. Each clause is scored by Aleph's compression $P - N - L + 1$ ($P$ positives and
 * $N$ negatives covered, $L$ literals with the head). A clause that covers no negative is not refined further, and one
 * whose refinements cannot beat the best score so far ($P - L \le$ best) is pruned. Coverage is decided by running the
 * clause with the background on omai-engine's Prolog (`consult`, `solve`).
 *
 * Stands in for a search below a bottom clause that records every clause evaluated with its decision and note, which
 * omai-engine does not have yet (ST-1 in OMAI_ENGINE_GAPS.md): omai's `ilp.progolAlgorithm` runs the covering loop and
 * keeps only the last and best clause of a search. The figures keep this code, carried over unchanged in behaviour
 * from the site's previous compute library, until the engine has it.
 */
import { type Clause, consult, type Database, solve, type Term, termVariables } from 'omai-engine/logic'
import type { BottomClause } from 'omai-engine/logic/ilp'
import { showClause } from '../../_shared/prolog-text'

/** A clause of the search: a subset of the bottom clause's literals, with its coverage and score. */
export interface SearchedClause {
  /** Indices of the bottom clause's body literals in the body, increasing. */
  readonly subset: readonly number[]
  /** The clause as Prolog text. */
  readonly text: string
  /** Indices of the positive examples it covers. */
  readonly positives: readonly number[]
  /** Indices of the negative examples it covers. */
  readonly negatives: readonly number[]
  /** Compression $P - N - L + 1$. */
  readonly score: number
}

/** One step of the search: the clause evaluated, what was decided, and the best clause so far. */
export interface BottomSearchStep {
  /** The clause evaluated. */
  readonly clause: SearchedClause
  /**
   * `refine`: its refinements join the queue; `consistent`: it covers no negative and is not refined; `pruned`: its
   * refinements cannot beat the best; `leaf`: no literal can be added.
   */
  readonly decision: 'refine' | 'consistent' | 'pruned' | 'leaf'
  /** The best clause covering no negative so far, or null. */
  readonly best: SearchedClause | null
  /** What was decided, in words. */
  readonly note: string
}

/** Options of `bottomClauseSearch`. */
export interface BottomSearchOptions {
  /** Stop after evaluating this many clauses (default 500). */
  maxClauses?: number
  /** The step limit of each coverage test (default 20 000); a test that hits it counts as failed. */
  maxSteps?: number
}

/**
 * The clause of a subset of a bottom clause's body literals.
 *
 * @param bottom - The bottom clause, as omai-engine's `bottomClause` returns it.
 * @param subset - Indices of its body literals to keep, in order.
 * @returns The clause.
 */
export function subsetClause(bottom: BottomClause, subset: readonly number[]): Clause {
  return { head: bottom.clause.head, body: subset.map((i) => bottom.clause.body[i]) }
}

/**
 * The search of the clauses below a bottom clause, one evaluated clause per step (see the file comment).
 *
 * @param bottom - The bottom clause, as omai-engine's `bottomClause` returns it.
 * @param background - The background knowledge, used for the coverage tests.
 * @param positives - The positive examples (ground atoms).
 * @param negatives - The negative examples (ground atoms).
 * @param options - The limits (see `BottomSearchOptions`).
 * @returns The steps in the order the clauses were evaluated; the last step's `best` is the clause returned.
 */
export function bottomClauseSearch(
  bottom: BottomClause,
  background: Database,
  positives: readonly Term[],
  negatives: readonly Term[],
  options: BottomSearchOptions = {},
): BottomSearchStep[] {
  const maxClauses = options.maxClauses ?? 500
  const maxSteps = options.maxSteps ?? 20_000
  const literals = bottom.clause.body
  const headVars = new Set(termVariables(bottom.clause.head).map((v) => v.name))
  const evaluate = (subset: readonly number[]): SearchedClause => {
    const clause = subsetClause(bottom, subset)
    const program = consult([clause], { base: background })
    const covers = (e: Term) => solve(program, e, { maxSolutions: 1, maxSteps, unknown: 'fail' }).answers.length > 0
    const pos = positives.flatMap((e, i) => (covers(e) ? [i] : []))
    const neg = negatives.flatMap((e, i) => (covers(e) ? [i] : []))
    return {
      subset,
      text: showClause(clause),
      positives: pos,
      negatives: neg,
      score: pos.length - neg.length - (subset.length + 1) + 1,
    }
  }
  // Literals that may follow a subset: after its last index, with every input variable already bound.
  const extensions = (subset: readonly number[]): number[] => {
    const bound = new Set(headVars)
    subset.forEach((i) => {
      bottom.inputs[i].forEach((v) => bound.add(v))
      bottom.outputs[i].forEach((v) => bound.add(v))
    })
    const last = subset.length ? subset[subset.length - 1] : -1
    return literals.flatMap((_, i) => (i > last && bottom.inputs[i].every((v) => bound.has(v)) ? [i] : []))
  }
  const steps: BottomSearchStep[] = []
  let best: SearchedClause | null = null
  const queue: number[][] = [[]]
  while (queue.length && steps.length < maxClauses) {
    const subset = queue.shift()!
    const clause = evaluate(subset)
    const P = clause.positives.length
    const N = clause.negatives.length
    const L = subset.length + 1
    let decision: BottomSearchStep['decision']
    let note: string
    if (N === 0 && P > 0) {
      if (!best || clause.score > best.score) best = clause
      decision = 'consistent'
      note = `Covers ${P} positives and no negative: score ${P} − 0 − ${L} + 1 = ${clause.score}. Adding literals cannot cover more positives, so it is not refined.`
    } else if (P === 0) {
      decision = 'pruned'
      note = `Covers no positive, and no refinement can cover one: pruned.`
    } else if (best && P - L <= best.score) {
      decision = 'pruned'
      note = `Covers ${P}+ ${N}−. A refinement covers at most ${P} positives with at least ${L + 1} literals, so it scores at most ${P - L}, no better than the best (${best.score}): pruned.`
    } else {
      const ext = extensions(subset)
      decision = ext.length ? 'refine' : 'leaf'
      for (const i of ext) queue.push([...subset, i])
      note = ext.length
        ? `Covers ${P}+ ${N}−, score ${clause.score}. It covers a negative, so its ${ext.length} refinement${ext.length > 1 ? 's' : ''} join the queue.`
        : `Covers ${P}+ ${N}−, score ${clause.score}. No literal of the bottom clause can be added.`
    }
    steps.push({ clause, decision, best, note })
  }
  return steps
}
