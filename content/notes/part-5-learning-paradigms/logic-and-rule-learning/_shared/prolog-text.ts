/**
 * Prolog text as the logic notes print it: a space after every argument comma and around infix operators
 * (`f(a, g(X))`, `X = Y`, `a :- b, c`), where omai-engine's `termToString` writes `writeq` style without spaces
 * (`f(a,g(X))`). Atoms and numbers are written by `termToString`, so quoting follows the engine.
 *
 * Stands in for a spacing option of `termToString` (`termToString(t, { spacing: 'standard' })`, ST-7 in
 * OMAI_ENGINE_GAPS.md).
 */

import { type Clause, standardOperators, type Term, termToString } from 'omai-engine/logic'

const OPS = standardOperators()

/** A term as spaced Prolog text, bracketed only where operator priorities require it. */
export function showTerm(t: Term, max = 1200): string {
  if (t.kind !== 'compound') return termToString(t)
  if (t.functor === '.' && t.args.length === 2) {
    const items: string[] = []
    let cur: Term = t
    while (cur.kind === 'compound' && cur.functor === '.' && cur.args.length === 2) {
      items.push(showTerm(cur.args[0], 999))
      cur = cur.args[1]
    }
    const tail = cur.kind === 'atom' && cur.name === '[]' ? '' : `|${showTerm(cur, 999)}`
    return `[${items.join(', ')}${tail}]`
  }
  if (t.args.length === 2) {
    const op = OPS.infix.get(t.functor)
    if (op) {
      const left = showTerm(t.args[0], op.type === 'yfx' ? op.priority : op.priority - 1)
      const right = showTerm(t.args[1], op.type === 'xfy' ? op.priority : op.priority - 1)
      const s = t.functor === ',' ? `${left}, ${right}` : `${left} ${t.functor} ${right}`
      return op.priority > max ? `(${s})` : s
    }
  }
  if (t.args.length === 1) {
    const op = OPS.prefix.get(t.functor)
    if (op) {
      const inner = showTerm(t.args[0], op.type === 'fy' ? op.priority : op.priority - 1)
      const sep = /^[a-z\\]/.test(t.functor) || /^[0-9(]/.test(inner) ? ' ' : ''
      const s = `${t.functor}${sep}${inner}`
      return op.priority > max ? `(${s})` : s
    }
  }
  return `${termToString({ kind: 'atom', name: t.functor })}(${t.args.map((a) => showTerm(a, 999)).join(', ')})`
}

/** A clause as spaced Prolog text ending in a full stop: `head.` or `head :- b1, b2.` */
export function showClause(c: Clause): string {
  const head = showTerm(c.head, 1199)
  return c.body.length ? `${head} :- ${c.body.map((b) => showTerm(b, 999)).join(', ')}.` : `${head}.`
}

/** Bindings as `{X = a, Y = f(Z)}`, in the order given. */
export function showBindings(bindings: readonly (readonly [string, Term])[]): string {
  return `{${bindings.map(([name, value]) => `${name} = ${showTerm(value)}`).join(', ')}}`
}
