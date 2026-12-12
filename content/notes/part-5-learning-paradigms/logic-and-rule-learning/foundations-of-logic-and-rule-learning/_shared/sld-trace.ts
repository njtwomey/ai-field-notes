/**
 * SLD resolution of a query against a definite program, one step at a time, with the SLD tree it grows: the
 * textbook state that a figure steps through and explains.
 *
 * A resolvent is a list of goals. Resolving its first goal $G$ against a clause $H \leftarrow B$ renamed apart (each
 * variable suffixed with the number of clause uses so far, `X_3`) with the most general unifier $\theta$ of $G$ and
 * $H$ gives the resolvent $(B, \text{rest})\theta$. The query's variables are kept instantiated, so the empty resolvent
 * is a solution with their bindings. When $G$ has several clauses whose heads unify, the others wait on a stack of
 * choice points; a goal with none fails, and the search backtracks to the most recent choice point (depth first, left
 * to right, clauses in program order: standard Prolog's order). Each step does one thing and draws one node: resolves
 * a goal with a clause, records a success, fails, or backtracks. Unification is omai-engine's `unify` and
 * `resolveSubstitution`, renaming its `renameTerm`. The program is pure Horn clauses: built-ins, cut and negation
 * are not interpreted, and a goal with no clauses ends the run with an error.
 *
 * Stands in for an SLD resolution trace whose steps carry the goal, the clause, the renamed head and the unifier of
 * each resolution, which omai-engine does not have yet (ST-1 in OMAI_ENGINE_GAPS.md): omai's `sldAlgorithm` steps by
 * Byrd box ports and its recorded tree keeps each resolvent as text, without the unifier or the clause used. The
 * figures keep this code, carried over unchanged in behaviour from the site's previous compute library, until the
 * engine has it.
 */
import {
  applySubstitution,
  type Clause,
  indicator,
  parseProgram,
  parseTerm,
  renameTerm,
  resolveSubstitution,
  type Term,
  termVariables,
  unify,
} from 'omai-engine/logic'
import { showTerm } from '../../_shared/prolog-text'

/** A definite program: its clauses in source order, and the clause indices of each predicate `name/arity`. */
export interface SldProgram {
  readonly clauses: readonly Clause[]
  readonly predicates: Readonly<Record<string, readonly number[]>>
}

/**
 * A program from Prolog text, read with omai-engine's `parseProgram`.
 *
 * @param source - The clauses, as Prolog text.
 * @returns The clauses and the clause indices of each predicate.
 */
export function sldProgram(source: string): SldProgram {
  const clauses = parseProgram(source).clauses
  const predicates: Record<string, number[]> = {}
  clauses.forEach((c, i) => (predicates[indicator(c.head)] ??= []).push(i))
  return { clauses, predicates }
}

/** A unifier as bindings in the order unification made them, each value fully resolved. */
export type Unifier = readonly (readonly [string, Term])[]

/**
 * What one step did. Every kind but `exhausted` names the tree node it created or closed: `start` the root,
 * `resolve` a child of `parent`, `success` and `fail` close the current node, and `error` ends the run.
 */
export type SldEvent =
  | { readonly kind: 'start'; readonly node: number }
  | {
      readonly kind: 'resolve'
      readonly node: number
      readonly parent: number
      /** The goal resolved and the clause used (renamed apart), with their most general unifier. */
      readonly goal: Term
      readonly clause: number
      readonly head: Term
      readonly unifier: Unifier
      /** True when the clause was taken from a choice point after backtracking. */
      readonly retry: boolean
      /** Clauses left at this choice point. */
      readonly alternatives: number
    }
  | { readonly kind: 'success'; readonly node: number; readonly solution: number }
  | { readonly kind: 'fail'; readonly node: number; readonly goal: Term; readonly reason: string }
  | { readonly kind: 'error'; readonly node: number; readonly goal: Term; readonly message: string }
  | { readonly kind: 'exhausted' }

/** A choice point: further clauses for a goal, with the resolvent and answer to resume with. */
export interface SldChoice {
  /** The tree node where the choice was made, and its depth. */
  readonly node: number
  readonly depth: number
  readonly goal: Term
  readonly rest: readonly Term[]
  readonly answer: readonly Term[]
  /** Clauses still to try, all with heads that unify with the goal. */
  readonly clauses: readonly number[]
}

/** A solution: the named query variables' values, and the tree node and step that found it. */
export interface SldSolution {
  readonly bindings: readonly { readonly name: string; readonly value: Term }[]
  readonly node: number
  readonly step: number
}

/** One state of `sldTrace`. */
export interface SldState {
  readonly t: number
  readonly terminated: boolean
  /** The current resolvent, or null after a success or failure (the next step backtracks). */
  readonly goals: readonly Term[] | null
  /** The query's variables under the current resolvent's substitution. */
  readonly answer: readonly Term[]
  /** The tree node of the current resolvent, and its depth. */
  readonly node: number
  readonly depth: number
  /** The choice points, oldest first: backtracking resumes the last. */
  readonly choices: readonly SldChoice[]
  /** Tree nodes so far, and clause uses so far (the suffix of renamed variables). */
  readonly nodes: number
  readonly renames: number
  readonly event: SldEvent
  readonly solutions: readonly SldSolution[]
  /** True once a branch was cut off at the depth limit. */
  readonly depthLimited: boolean
}

/** Options of `sldTrace`. */
export interface SldOptions {
  /** Branches deeper than this many steps fail (default 200). */
  readonly maxDepth?: number
  /** The most states recorded (default 400). */
  readonly maxStates?: number
}

const conjuncts = (t: Term): Term[] =>
  t.kind === 'compound' && t.functor === ',' && t.args.length === 2
    ? [...conjuncts(t.args[0]), ...conjuncts(t.args[1])]
    : [t]

/**
 * SLD resolution of `query` against `program`, every state from the query (step 0) until no choice point is left, a
 * goal has no clauses (an error), or `maxStates` states are recorded.
 *
 * @param program - The program, as `sldProgram` returns it.
 * @param query - The query text; its variables whose names start with `_` are left out of the solutions.
 * @param options - The depth limit and the most states.
 * @returns The states, in order.
 */
export function sldTrace(program: SldProgram, query: string, options: SldOptions = {}): SldState[] {
  const maxDepth = options.maxDepth ?? 200
  const maxStates = options.maxStates ?? 400
  const q = parseTerm(query)
  const names = termVariables(q).map((v) => v.name)
  const named = names.flatMap((name, i) => (name.startsWith('_') ? [] : [{ name, i }]))
  const applyAll = (ts: readonly Term[], theta: ReadonlyMap<string, Term>) => ts.map((x) => applySubstitution(x, theta))

  /** Clauses of the goal's predicate whose head unifies with it, in program order; null for an unknown predicate. */
  const viable = (goal: Term): number[] | null => {
    const clauses = program.predicates[indicator(goal)]
    if (!clauses) return null
    return clauses.filter(
      (i) =>
        unify(
          goal,
          renameTerm(program.clauses[i].head, (n) => `${n}_probe`),
        ) !== null,
    )
  }

  const resolveWith = (
    s: SldState,
    i: number,
    goal: Term,
    rest: readonly Term[],
    answer: readonly Term[],
    parent: number,
    depth: number,
    choices: readonly SldChoice[],
    retry: boolean,
    alternatives: number,
  ): SldState => {
    const use = s.renames + 1
    const rename = (n: string) => `${n === '_' ? '_G' : n}_${use}`
    const c = program.clauses[i]
    const head = renameTerm(c.head, rename)
    const body = c.body.map((b) => renameTerm(b, rename))
    const theta = resolveSubstitution(unify(goal, head) ?? new Map())
    const node = s.nodes
    return {
      ...s,
      t: s.t + 1,
      goals: applyAll([...body, ...rest], theta),
      answer: applyAll(answer, theta),
      node,
      depth,
      choices,
      nodes: s.nodes + 1,
      renames: use,
      event: { kind: 'resolve', node, parent, goal, clause: i, head, unifier: [...theta], retry, alternatives },
    }
  }

  const fail = (s: SldState, goal: Term, reason: string, depthLimited = s.depthLimited): SldState => ({
    ...s,
    t: s.t + 1,
    goals: null,
    depthLimited,
    event: { kind: 'fail', node: s.node, goal, reason },
  })

  const step = (s: SldState): SldState => {
    if (s.goals === null) {
      if (s.choices.length === 0) return { ...s, t: s.t + 1, terminated: true, event: { kind: 'exhausted' } }
      const c = s.choices[s.choices.length - 1]
      const below = s.choices.slice(0, -1)
      const [i, ...left] = c.clauses
      const choices = left.length ? [...below, { ...c, clauses: left }] : below
      return resolveWith(s, i, c.goal, c.rest, c.answer, c.node, c.depth + 1, choices, true, left.length)
    }
    if (s.goals.length === 0) {
      const solutions = [
        ...s.solutions,
        { bindings: named.map((v) => ({ name: v.name, value: s.answer[v.i] })), node: s.node, step: s.t + 1 },
      ]
      return {
        ...s,
        t: s.t + 1,
        goals: null,
        solutions,
        event: { kind: 'success', node: s.node, solution: solutions.length - 1 },
      }
    }
    const [g, ...rest] = s.goals
    if (s.depth >= maxDepth) return fail(s, g, `depth limit ${maxDepth} reached`, true)
    const key = indicator(g)
    const options = g.kind === 'var' || g.kind === 'num' ? null : viable(g)
    if (options === null)
      return {
        ...s,
        t: s.t + 1,
        goals: null,
        terminated: true,
        event: { kind: 'error', node: s.node, goal: g, message: `unknown procedure ${key}` },
      }
    if (options.length === 0) return fail(s, g, `no clause head for ${key} unifies with ${showTerm(g)}`)
    const [i, ...left] = options
    const choices = left.length
      ? [...s.choices, { node: s.node, depth: s.depth, goal: g, rest, answer: s.answer, clauses: left }]
      : s.choices
    return resolveWith(s, i, g, rest, s.answer, s.node, s.depth + 1, choices, false, left.length)
  }

  let s: SldState = {
    t: 0,
    terminated: false,
    goals: conjuncts(q),
    answer: names.map((name) => ({ kind: 'var', name })),
    node: 0,
    depth: 0,
    choices: [],
    nodes: 1,
    renames: 0,
    event: { kind: 'start', node: 0 },
    solutions: [],
    depthLimited: false,
  }
  const states = [s]
  while (!s.terminated && states.length < maxStates) {
    s = step(s)
    states.push(s)
  }
  return states
}

/** The bindings of a solution as `X = a, Y = b` (`true` when none is bound; unbound variables are left out). */
export function formatSolution(solution: SldSolution): string {
  const bound = solution.bindings.filter((b) => !(b.value.kind === 'var' && b.value.name === b.name))
  if (bound.length === 0) return 'true'
  return bound.map((b) => `${b.name} = ${showTerm(b.value)}`).join(', ')
}

/** How a node ended: `open` or `expanded` at the last state, a `success`, a `failure`, the depth `limit`, or an `error`. */
export type SldNodeStatus = 'open' | 'expanded' | 'success' | 'failure' | 'limit' | 'error'

/** A node of the SLD tree. */
export interface SldNode {
  readonly id: number
  readonly parent: number | null
  /** The goal resolved at the parent to reach this node, the clause used and the unifier (none for the root). */
  readonly goal: Term | null
  readonly clause: number | null
  readonly unifier: Unifier
  /** The resolvent at this node (empty for a success). */
  readonly goals: readonly Term[]
  /** How the node ended, as of the last state. */
  readonly status: SldNodeStatus
  /** The step that created the node, and the step that closed it, if any. */
  readonly created: number
  readonly closed: number | null
  /** For a success, its index among the solutions; for a failure or error, the reason. */
  readonly solution: number | null
  readonly reason: string | null
}

/**
 * The SLD tree of a run from its states in step order. Statuses are as of the last state; read a node's `created`
 * and `closed` against a step $t$ to draw the tree at step $t$.
 *
 * @param states - Every state of a run of `sldTrace`, in order.
 * @returns The nodes, each at the index of its id.
 */
export function sldTree(states: readonly SldState[]): SldNode[] {
  type Mutable = { -readonly [K in keyof SldNode]: SldNode[K] }
  const nodes: Mutable[] = []
  for (const s of states) {
    const e = s.event
    const open = { status: 'open' as const, created: s.t, closed: null, solution: null, reason: null }
    switch (e.kind) {
      case 'start':
        nodes[0] = { id: 0, parent: null, goal: null, clause: null, unifier: [], goals: s.goals ?? [], ...open }
        break
      case 'resolve': {
        const p = nodes[e.parent]
        if (p && p.status === 'open') p.status = 'expanded'
        nodes[e.node] = {
          id: e.node,
          parent: e.parent,
          goal: e.goal,
          clause: e.clause,
          unifier: e.unifier,
          goals: s.goals ?? [],
          ...open,
        }
        break
      }
      case 'success':
        Object.assign(nodes[e.node], { status: 'success', closed: s.t, solution: e.solution })
        break
      case 'fail': {
        const n = nodes[e.node]
        if (n.status === 'open')
          Object.assign(n, {
            status: s.depthLimited && /depth limit/.test(e.reason) ? 'limit' : 'failure',
            closed: s.t,
            reason: e.reason,
          })
        break
      }
      case 'error':
        Object.assign(nodes[e.node], { status: 'error', closed: s.t, reason: e.message })
        break
      case 'exhausted':
        break
    }
  }
  return nodes
}
