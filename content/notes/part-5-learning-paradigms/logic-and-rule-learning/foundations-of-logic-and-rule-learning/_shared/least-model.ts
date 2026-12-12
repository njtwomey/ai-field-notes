/**
 * Forward chaining: the least Herbrand model of a definite, function-free program by iterating the immediate
 * consequence operator over the whole program, the bottom-up counterpart of SLD resolution, with how each fact was
 * first derived.
 *
 * Naive bottom-up evaluation (van Emden and Kowalski, 1976; Lloyd, 1987, "Foundations of Logic Programming", §6):
 * iterate $T_P$ from the empty set, $T_P(I) = \{ h\theta : (h \leftarrow b_1, \dots, b_n) \in P,\ b_i\theta \in I \}$
 * with $\theta$ ground. Round 1 holds the program's facts; round $k$ adds the facts of $T_P \uparrow k$ that
 * $T_P \uparrow (k - 1)$ lacks, and the run stops at the fixpoint, the least model. Body goals are matched left to right
 * against the facts known before the round with omai-engine's `matchTerm`; the tests `=`, `\=`, `==` and `\==` are
 * allowed once their arguments are bound. Rules must be range-restricted and facts ground; anything else is reported in
 * the result's `error` rather than thrown.
 *
 * Stands in for naive forward chaining over a whole definite program that records the clause, bindings and premises of
 * each fact and the round that added it, which omai-engine does not have yet (ST-1 in OMAI_ENGINE_GAPS.md): omai's
 * `datalogAlgorithm` evaluates stratum by stratum, so its rounds are not those of $T_P$ on the whole program, and its
 * derivations keep no bindings. The figures keep this code, carried over unchanged in behaviour from the site's
 * previous compute library, until the engine has it.
 */
import {
  applySubstitution,
  type Clause,
  indicator,
  isGround,
  matchTerm,
  type Substitution,
  type Term,
  termEquals,
  termVariables,
  unify,
} from 'omai-engine/logic'
import { showTerm } from '../../_shared/prolog-text'

/** A fact of the least model, with how it was first derived. */
export interface DerivedFact {
  /** The ground atom, and it as text. */
  readonly term: Term
  readonly text: string
  /** The round that added it: 1 for the program's facts. */
  readonly round: number
  /** The clause (index into the program) that derived it. */
  readonly clause: number
  /** The bindings of the clause's variables that derived it, in order of first use in the body (none for a fact). */
  readonly substitution: readonly (readonly [string, Term])[]
  /** The facts (indices into `facts`) its body goals matched, in body order; built-in tests are left out. */
  readonly premises: readonly number[]
}

/** The outcome of `leastHerbrandModel`. */
export interface LeastModelResult {
  /** Every fact derived, in the order added (by round, then clause, then match). */
  readonly facts: readonly DerivedFact[]
  /** The number of rounds that added facts. */
  readonly rounds: number
  /** True when a further round added nothing. */
  readonly fixpoint: boolean
  /** Why the run stopped early, or null. */
  readonly error: string | null
}

/** Options of `leastHerbrandModel`: the most rounds after the first (default 50) and the most facts (default 5000). */
export interface LeastModelOptions {
  readonly maxRounds?: number
  readonly maxFacts?: number
}

const TESTS = new Set(['=/2', '\\=/2', '==/2', '\\==/2'])

/** One built-in test under θ: θ (extended, for `=`), null when it fails, or an error message. */
function builtin(goal: Term, theta: Substitution): Substitution | null | string {
  const g = applySubstitution(goal, theta)
  if (g.kind !== 'compound') return null
  const [a, b] = g.args
  const key = indicator(g)
  if (key === '=/2') return unify(a, b, theta)
  if (!isGround(a) || !isGround(b)) return `the test ${showTerm(g)} needs its arguments bound`
  if (key === '\\=/2') return unify(a, b) === null ? theta : null
  if (key === '==/2') return termEquals(a, b) ? theta : null
  return termEquals(a, b) ? null : theta
}

/**
 * The least Herbrand model of a definite, function-free program by naive iteration of $T_P$ from the empty set (see
 * the file comment). Problems (a non-ground fact, an unsafe rule, negation, a test on unbound arguments, a limit) end
 * the run with `error` set.
 *
 * @param clauses - The program's clauses, as omai-engine's `parseProgram` returns them.
 * @param options - Limits on the rounds and the facts.
 * @returns The facts with their derivations, the number of rounds, whether the fixpoint was reached, and any error.
 */
export function leastHerbrandModel(clauses: readonly Clause[], options: LeastModelOptions = {}): LeastModelResult {
  const maxRounds = options.maxRounds ?? 50
  const maxFacts = options.maxFacts ?? 5000
  const facts: DerivedFact[] = []
  const known = new Set<string>()
  const byPredicate = new Map<string, number[]>()
  const add = (f: Omit<DerivedFact, 'text'>) => {
    const text = showTerm(f.term)
    if (known.has(text)) return
    known.add(text)
    const key = indicator(f.term)
    if (!byPredicate.has(key)) byPredicate.set(key, [])
    byPredicate.get(key)!.push(facts.length)
    facts.push({ ...f, text })
  }
  const stop = (rounds: number, error: string | null, fixpoint = false): LeastModelResult => ({
    facts,
    rounds,
    fixpoint,
    error,
  })
  // The bindings of a clause's variables in order of first use in its body.
  const ordered = (c: Clause, theta: Substitution) => {
    const names = [...new Set(c.body.flatMap((g) => termVariables(g).map((v) => v.name)))]
    return names.flatMap((name) => {
      const value = applySubstitution({ kind: 'var', name }, theta)
      return value.kind === 'var' && value.name === name ? [] : [[name, value] as const]
    })
  }

  // Round 1: T_P ↑ 1, the program's facts.
  for (let c = 0; c < clauses.length; c++) {
    const { head, body } = clauses[c]
    if (body.length > 0) continue
    if (!isGround(head)) return stop(0, `the fact ${showTerm(head)} has a variable: facts must be ground`)
    add({ term: head, round: 1, clause: c, substitution: [], premises: [] })
  }
  let rounds = facts.length > 0 ? 1 : 0
  for (let round = 2; round <= maxRounds + 1; round++) {
    const before = facts.length
    // Facts known at the start of the round: T_P is applied to T_P ↑ (round − 1) only.
    const visible = (key: string) => (byPredicate.get(key) ?? []).filter((i) => i < before)
    const found: Omit<DerivedFact, 'text'>[] = []
    for (let c = 0; c < clauses.length; c++) {
      const { head, body } = clauses[c]
      if (body.length === 0) continue
      let partial: { theta: Substitution; premises: number[] }[] = [{ theta: new Map(), premises: [] }]
      for (const goal of body) {
        if (goal.kind === 'var' || goal.kind === 'num')
          return stop(rounds, `clause ${c + 1}: the goal ${showTerm(goal)} cannot be called`)
        const key = indicator(goal)
        const next: { theta: Substitution; premises: number[] }[] = []
        if (TESTS.has(key)) {
          for (const p of partial) {
            const theta = builtin(goal, p.theta)
            if (typeof theta === 'string') return stop(rounds, `clause ${c + 1}: ${theta}`)
            if (theta) next.push({ theta, premises: p.premises })
          }
        } else {
          if (key.startsWith('\\+/'))
            return stop(rounds, `clause ${c + 1}: negation (\\+) is not part of a definite program`)
          for (const p of partial)
            for (const i of visible(key)) {
              const theta = matchTerm(goal, facts[i].term, p.theta)
              if (theta) next.push({ theta, premises: [...p.premises, i] })
            }
        }
        partial = next
        if (partial.length === 0) break
      }
      for (const p of partial) {
        const term = applySubstitution(head, p.theta)
        if (!isGround(term))
          return stop(
            rounds,
            `clause ${c + 1} derives ${showTerm(term)}, which has a variable: every head variable must occur in a body atom`,
          )
        found.push({ term, round, clause: c, substitution: ordered(clauses[c], p.theta), premises: p.premises })
      }
    }
    for (const f of found) {
      add(f)
      if (facts.length > maxFacts) return stop(round, `more than ${maxFacts} facts: stopped`)
    }
    if (facts.length === before) return stop(rounds, null, true)
    rounds = round
  }
  return stop(rounds, `no fixpoint after ${maxRounds} rounds`)
}

/** The outcome of `herbrandBaseSize`: the constants, the predicates (`name/arity`) and the size of the base. */
export interface HerbrandBase {
  readonly constants: string[]
  readonly predicates: string[]
  readonly size: number
}

/**
 * The size of the Herbrand base of a function-free program, $\sum_p \lvert C \rvert^{\operatorname{arity}(p)}$ over its
 * predicates $p$ (built-in tests left out), with $C$ the constants that occur in it (one invented constant when there
 * are none). The least model is a subset of it.
 *
 * @param clauses - The program's clauses.
 * @returns The constants, the predicates and the size of the base.
 */
export function herbrandBaseSize(clauses: readonly Clause[]): HerbrandBase {
  const constants = new Set<string>()
  const predicates = new Map<string, number>()
  const walk = (t: Term): void => {
    if (t.kind === 'atom') constants.add(t.name)
    else if (t.kind === 'num') constants.add(String(t.value))
    else if (t.kind === 'compound') t.args.forEach(walk)
  }
  for (const { head, body } of clauses)
    for (const g of [head, ...body]) {
      const key = g.kind === 'atom' || g.kind === 'compound' ? indicator(g) : null
      if (!key || TESTS.has(key)) continue
      predicates.set(key, g.kind === 'compound' ? g.args.length : 0)
      if (g.kind === 'compound') g.args.forEach(walk)
    }
  const c = Math.max(1, constants.size)
  const size = [...predicates.values()].reduce((s, arity) => s + c ** arity, 0)
  return { constants: [...constants], predicates: [...predicates.keys()], size }
}
