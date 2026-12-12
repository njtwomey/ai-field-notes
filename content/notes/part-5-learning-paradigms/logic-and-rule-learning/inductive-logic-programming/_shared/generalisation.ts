/**
 * Plotkin's generality theory one comparison at a time, for the stepped figures: the least general generalisation
 * (lgg) of two terms with every subterm comparison recorded, the lgg of two clauses one literal pair at a time, Golem's
 * relative lgg with its stages, and the backtracking search for a substitution $\theta$ with $C\theta \subseteq D$.
 *
 * The results come from omai-engine's `logic/ilp` where it has them: `reduceClause` reduces a clause and
 * `headConnected` keeps the head-linked literals, and the figures cross-check a trace's result against `lgg`,
 * `lggClauses`, `rlgg` and `thetaSubsumes`. The traces themselves are composed here from the engine's terms and one-way
 * matching (`matchTerm`). Stands in for the traced versions omai-engine does not have yet (`lggTrace`,
 * `lggClausesTrace`, `rlggTrace`, `thetaSubsumptionTrace`; ST-1 in OMAI_ENGINE_GAPS.md).
 *
 * Variables are compared by name, as the engine does: the variables of the inputs are generalised like constants, and
 * the variables an lgg introduces are named A, B, C, … in order of creation, skipping names the inputs use.
 */

import {
  type Clause,
  compound,
  indicator,
  isGround,
  matchTerm,
  type Substitution,
  type Term,
  termEquals,
  termVariables,
  variable,
} from 'omai-engine/logic'
import { headConnected, reduceClause } from 'omai-engine/logic/ilp'

// ── Least general generalisation ─────────────────────────────────────────────────────────────────────────────────

/** What one comparison did: kept (identical), descended into (same functor), or replaced by a new or earlier variable. */
export type LggAction = 'same' | 'descend' | 'new' | 'reuse'

/** One comparison of two subterms. */
export interface LggStep {
  /** The position of the pair, as argument indices from the root (empty for the root). */
  readonly path: readonly number[]
  readonly left: Term
  readonly right: Term
  readonly action: LggAction
  /** The variable that replaces the pair (for `new` and `reuse`), else null. */
  readonly variable: Term | null
}

/** A pair of differing subterms and the variable that stands for it. */
export interface LggPair {
  readonly left: Term
  readonly right: Term
  readonly variable: Term
}

/** The table of pairs shared by the literals of one generalisation, and the variable names it may not use. */
export interface LggTable {
  readonly pairs: LggPair[]
  readonly taken: ReadonlySet<string>
}

/** A new table whose variable names avoid every variable of `terms`. */
export function lggTable(terms: readonly Term[] = []): LggTable {
  return { pairs: [], taken: new Set(termVariables(terms).map((v) => v.name)) }
}

/** The name of the next lgg variable: A to Z, then V26, V27, …, skipping taken names. */
function nextName(table: LggTable): string {
  const used = new Set(table.pairs.map((p) => (p.variable.kind === 'var' ? p.variable.name : '')))
  for (let i = 0; ; i++) {
    const name = i < 26 ? String.fromCharCode(65 + i) : `V${i}`
    if (!used.has(name) && !table.taken.has(name)) return name
  }
}

/**
 * The lgg of two terms with every comparison appended to `steps`, root first, arguments left to right: identical
 * subterms are kept, compounds with the same functor and arity are compared argument by argument, and any other pair
 * becomes the table's variable for it (a new one the first time).
 *
 * @param a - The first term.
 * @param b - The second term.
 * @param table - The pairs met so far, extended with new ones; share one across the literals of a clause.
 * @param steps - Where the comparisons are appended.
 * @param path - The position of `a` and `b` in an enclosing term.
 * @returns The generalisation.
 */
export function termLggTraced(
  a: Term,
  b: Term,
  table: LggTable = lggTable([a, b]),
  steps: LggStep[] = [],
  path: readonly number[] = [],
): Term {
  if (termEquals(a, b)) {
    steps.push({ path, left: a, right: b, action: 'same', variable: null })
    return a
  }
  if (a.kind === 'compound' && b.kind === 'compound' && a.functor === b.functor && a.args.length === b.args.length) {
    steps.push({ path, left: a, right: b, action: 'descend', variable: null })
    const args = a.args.map((x, i) => termLggTraced(x, b.args[i], table, steps, [...path, i]))
    return compound(a.functor, args)
  }
  const seen = table.pairs.find((p) => termEquals(p.left, a) && termEquals(p.right, b))
  if (seen) {
    steps.push({ path, left: a, right: b, action: 'reuse', variable: seen.variable })
    return seen.variable
  }
  const v = variable(nextName(table))
  table.pairs.push({ left: a, right: b, variable: v })
  steps.push({ path, left: a, right: b, action: 'new', variable: v })
  return v
}

/** One pair of literals generalised in a clause lgg. */
export interface LiteralPairStep {
  /** The literal's number in the first clause (0 is the head, k + 1 body literal k). */
  readonly left: number
  /** The literal's number in the second clause. */
  readonly right: number
  readonly literal: Term
  /** Whether the literal repeats one already in the body (and is dropped). */
  readonly duplicate: boolean
  /** The table of pairs after this literal. */
  readonly pairs: readonly LggPair[]
}

/**
 * The lgg of two clauses, one literal pair per step: the heads first, then every pair of body literals with the same
 * predicate, the first clause's literals in the outer loop, with one table of pairs throughout. Not reduced. Null when
 * the heads have different predicates. The clause is a variant of omai-engine's `lggClauses`.
 */
export function clauseLggTrace(c: Clause, d: Clause): { steps: LiteralPairStep[]; clause: Clause } | null {
  if (indicator(c.head) !== indicator(d.head)) return null
  const table = lggTable([c.head, ...c.body, d.head, ...d.body])
  const head = termLggTraced(c.head, d.head, table)
  const steps: LiteralPairStep[] = [{ left: 0, right: 0, literal: head, duplicate: false, pairs: [...table.pairs] }]
  const body: Term[] = []
  c.body.forEach((x, i) =>
    d.body.forEach((y, j) => {
      if (indicator(x) !== indicator(y)) return
      const lit = termLggTraced(x, y, table)
      const duplicate = body.some((l) => termEquals(l, lit))
      if (!duplicate) body.push(lit)
      steps.push({ left: i + 1, right: j + 1, literal: lit, duplicate, pairs: [...table.pairs] })
    }),
  )
  return { steps, clause: { head, body } }
}

/** The stages of a relative least general generalisation. */
export interface RelativeLgg {
  /** The lgg of e1 :- B and e2 :- B. */
  readonly raw: Clause
  readonly steps: readonly LiteralPairStep[]
  /** Body literals dropped because they are ground (facts of B). */
  readonly ground: readonly Term[]
  /** Body literals dropped because no chain of shared variables links them to the head. */
  readonly unlinked: readonly Term[]
  /** The head-linked literals left. */
  readonly linked: Clause
  /** The linked clause reduced: the result. */
  readonly clause: Clause
}

/**
 * Golem's relative lgg of two ground examples with respect to ground background facts B (Muggleton and Feng, 1990):
 * the lgg of e1 :- B and e2 :- B, without its ground literals and those not linked to the head (omai-engine's
 * `headConnected`), then reduced (`reduceClause`). Null when the examples have different predicates.
 */
export function relativeLggTrace(e1: Term, e2: Term, background: readonly Term[]): RelativeLgg | null {
  const lgg = clauseLggTrace({ head: e1, body: background }, { head: e2, body: background })
  if (!lgg) return null
  const ground = lgg.clause.body.filter((l) => isGround(l))
  const open: Clause = { head: lgg.clause.head, body: lgg.clause.body.filter((l) => !isGround(l)) }
  const linked = headConnected(open)
  const unlinked = open.body.filter((l) => !linked.body.includes(l))
  return { raw: lgg.clause, steps: lgg.steps, ground, unlinked, linked, clause: reduceClause(linked) }
}

// ── θ-subsumption ────────────────────────────────────────────────────────────────────────────────────────────────

/** What a step of the subsumption search did. */
export type SubsumptionEvent = 'start' | 'match' | 'clash' | 'backtrack' | 'subsumes' | 'fails'

/** One state of the subsumption search. */
export interface SubsumptionStep {
  readonly event: SubsumptionEvent
  /** The literal of C treated (0 is the head, k + 1 body literal k), or null at the start and end. */
  readonly literal: number | null
  /** The literal of D it was matched against (same numbering), or null. */
  readonly target: number | null
  /** The target chosen for each literal of C mapped so far. */
  readonly assignment: readonly number[]
  /** The bindings of C's variables so far, in the order they were made. */
  readonly theta: readonly (readonly [string, Term])[]
  readonly note: string
}

/**
 * Every state of the backtracking search for θ with Cθ ⊆ D, one match attempt per state: the literals of C in the
 * written order (the head first), each tried against the next literal of D with its predicate by one-way matching
 * (omai-engine's `matchTerm`, which treats D's variables as constants), extending θ; when no literal of D is left for
 * one, the search backtracks to the previous literal and tries its next target. The last state is `subsumes` or
 * `fails`, and agrees with omai-engine's `thetaSubsumes`.
 *
 * @param c - The clause C.
 * @param d - The clause D.
 * @param show - How terms print in the notes.
 * @param maxSteps - The most states before giving up (default 2000).
 * @returns The states.
 */
export function thetaSubsumptionTrace(
  c: Clause,
  d: Clause,
  show: (t: Term) => string,
  maxSteps = 2000,
): SubsumptionStep[] {
  const cl = [c.head, ...c.body]
  const dl = [d.head, ...d.body]
  const name = (k: number) => (k === 0 ? 'the head' : `body literal ${k}`)
  const targets = cl.map((lit, k) =>
    k === 0
      ? indicator(dl[0]) === indicator(lit)
        ? [0]
        : []
      : dl.flatMap((m, j) => (j > 0 && indicator(m) === indicator(lit) ? [j] : [])),
  )
  const steps: SubsumptionStep[] = []
  const pairs = (s: Substitution) => [...s.entries()] as [string, Term][]
  const record = (
    event: SubsumptionEvent,
    literal: number | null,
    target: number | null,
    assignment: readonly number[],
    theta: Substitution,
    note: string,
  ) => steps.push({ event, literal, target, assignment: [...assignment], theta: pairs(theta), note })
  record(
    'start',
    null,
    null,
    [],
    new Map(),
    `Map the ${cl.length} literals of C onto literals of D in order, the head first.`,
  )
  const choice: number[] = [0]
  const thetas: Substitution[] = [new Map()]
  const assignment: number[] = []
  let i = 0
  while (steps.length < maxSteps) {
    if (i === cl.length) {
      record(
        'subsumes',
        null,
        null,
        assignment,
        thetas[i],
        'Every literal of C is mapped onto a literal of D, so C θ-subsumes D.',
      )
      return steps
    }
    const candidates = targets[i]
    if (choice[i] >= candidates.length) {
      if (i === 0) {
        record(
          'fails',
          0,
          null,
          [],
          new Map(),
          candidates.length === 0
            ? 'The heads have different predicates, so no substitution maps C into D.'
            : 'Every choice has been tried, so C does not θ-subsume D.',
        )
        return steps
      }
      const reason =
        candidates.length === 0
          ? `no literal of D has the predicate ${indicator(cl[i])}`
          : `${name(i)} of C, ${show(cl[i])}, has no target left`
      i -= 1
      assignment.pop()
      choice[i] += 1
      record(
        'backtrack',
        i,
        null,
        assignment,
        thetas[i],
        `Backtrack: ${reason}. Undo the choice for ${name(i)} and try its next target.`,
      )
      continue
    }
    const j = candidates[choice[i]]
    const matched = matchTerm(cl[i], dl[j], thetas[i])
    if (matched) {
      // New bindings in the order C's variables occur in the literal (the engine's matcher binds right to left).
      const before = thetas[i]
      const fresh = termVariables(cl[i]).filter((v) => !before.has(v.name) && matched.has(v.name))
      const theta = new Map(before)
      for (const v of fresh) theta.set(v.name, matched.get(v.name)!)
      assignment.push(j)
      thetas[i + 1] = theta
      record(
        'match',
        i,
        j,
        assignment,
        theta,
        `${show(cl[i])} matches ${show(dl[j])}${
          fresh.length
            ? `, binding ${fresh.map((v) => `${v.name} ↦ ${show(theta.get(v.name)!)}`).join(', ')}`
            : ' with the bindings already made'
        }.`,
      )
      i += 1
      choice[i] = 0
    } else {
      record(
        'clash',
        i,
        j,
        assignment,
        thetas[i],
        `${show(cl[i])} does not match ${show(dl[j])} under the bindings so far.`,
      )
      choice[i] += 1
    }
  }
  record('fails', null, null, [], new Map(), `Stopped after ${maxSteps} steps.`)
  return steps
}
