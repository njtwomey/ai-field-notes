import { useEffect, useMemo } from 'react'
import {
  applySubstitution,
  occursIn,
  parseTerm,
  termToString,
  unificationAlgorithm,
  type Equation,
  type MMRule,
  type MMState,
  type Term,
} from 'omai-engine/logic'
import { iterate } from 'omai-engine/trace'
import { FigureFrame, Player, Select, Toggle, usePlayback, useParams } from 'omai-render/react'
import { cn } from '@/lib/utils'

const PAIRS = [
  { value: 'worked', label: 'p(f(X), Y, b) = p(Z, g(Z), W)' },
  { value: 'chain', label: 'f(X, Y, Z) = f(g(Y), h(Z), a)' },
  { value: 'clash', label: 'f(X, X) = f(a, b)' },
  { value: 'occurs', label: 'f(X, g(X)) = f(Y, Y)' },
  { value: 'head', label: 'grandparent(ann, W) = grandparent(X1, Z1)' },
  { value: 'list', label: 'p(X, [Y | T]) = p(1, [2, 3])' },
] as const
type PairName = (typeof PAIRS)[number]['value']

type Rule = 'start' | MMRule
const RULE_TEXT: Record<Rule, string> = {
  start: 'start',
  delete: 'delete',
  decompose: 'decompose',
  conflict: 'conflict: fail',
  swap: 'swap',
  eliminate: 'eliminate',
  check: 'occurs check: fail',
  solved: 'done',
}

/** A term as text with a space after each argument comma: f(X, Y). */
const show = (t: Term) => termToString(t).replace(/,(?=\S)/g, ', ')
const eq = (e: Equation) => `${show(e.left)} = ${show(e.right)}`
/** The symbol a term starts with, as name/arity, or the number itself. */
const symbol = (t: Term) =>
  t.kind === 'compound' ? `${t.functor}/${t.args.length}` : t.kind === 'atom' ? `${t.name}/0` : show(t)
const bindings = (solved: readonly Equation[]) => `{${solved.map(eq).join(', ')}}`

/** One state of the walk-through in words, from the rule the step applied. */
function note(s: MMState, start: Equation): string {
  const e = s.last?.equation
  if (s.last === null || !e) {
    return s.last?.rule === 'solved'
      ? 'No equations are left: the solved bindings are a most general unifier.'
      : `Start with the equation ${eq(start)}.`
  }
  const { left, right } = e
  switch (s.last.rule) {
    case 'delete':
      return `Delete ${eq(e)}: both sides are the same term.`
    case 'decompose':
      return `Decompose ${eq(e)}: the same symbol ${symbol(left)}, so the arguments must be equal pairwise: ${s.pending
        .slice(0, left.kind === 'compound' ? left.args.length : 0)
        .map(eq)
        .join(', ')}.`
    case 'conflict':
      return `Fail: ${show(left)} and ${show(right)} start with different symbols (${symbol(left)} and ${symbol(right)}).`
    case 'swap':
      return `Swap ${eq(e)} to ${show(right)} = ${show(left)}, so the variable is on the left.`
    case 'check':
      return `Fail: ${show(left)} occurs in ${show(right)}, so no finite term satisfies ${eq(e)}.`
    case 'eliminate': {
      const x = show(left)
      const cyclic = left.kind === 'var' && occursIn(left.name, right)
      return cyclic
        ? `Bind ${x} ↦ ${show(right)} without the occurs check: ${x} stands for an infinite term.`
        : `Eliminate ${x}: bind ${x} ↦ ${show(right)} and replace ${x} by it in every other equation and binding.`
    }
    case 'solved':
      return 'No equations are left: the solved bindings are a most general unifier.'
  }
}

/** Martelli and Montanari's unification, one rule per step. */
export function UnificationStepper() {
  const { values, set } = useParams({ pair: 'worked' as PairName, occursCheck: true as boolean })
  const { states, a, start } = useMemo(() => {
    const [l, r] = PAIRS.find((p) => p.value === values.pair)!.label.split(' = ')
    const equation: Equation = { left: parseTerm(l), right: parseTerm(r) }
    const algorithm = unificationAlgorithm([equation], { occursCheck: values.occursCheck })
    return {
      states: Array.from(iterate(algorithm, { maxSteps: 1000 }), (x) => x.state),
      a: equation.left,
      start: equation,
    }
  }, [values.pair, values.occursCheck])
  // The step resets to 0 when the equation or the occurs check changes.
  const playback = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [states, pause, seek])
  const t = Math.min(playback.frame, states.length - 1)
  const s = states[t]
  const final = states[states.length - 1]
  const rule: Rule = s.last?.rule ?? 'start'
  const failed = s.status === 'clash' || s.status === 'occurs'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Unification as solving equations"
      playback={playback}
      controls={
        <>
          <Select
            label="equation s = t"
            value={values.pair}
            options={PAIRS.map(({ value, label }) => ({ value, label }))}
            onChange={(v) => set({ pair: v })}
          />
          <Toggle label="occurs check" value={values.occursCheck} onChange={(v) => set({ occursCheck: v })} />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(k) => `step ${Math.min(k, states.length - 1)} of ${states.length - 1}`}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'rule', value: RULE_TEXT[rule] },
        { label: 'equations left', value: s.pending.length },
        { label: 'bindings', value: s.solved.length },
        {
          label: 'result',
          value:
            final.status === 'unified'
              ? `mgu ${bindings(final.solved)}; common instance ${show(
                  applySubstitution(a, new Map(final.solved.map((e) => [termToString(e.left), e.right]))),
                )}`
              : 'no unifier',
        },
      ]}
      caption="Pick an equation between two terms and step through it. Each step treats the first equation still to solve: delete it when both sides are identical, decompose it when both sides start with the same function symbol, fail when they start with different ones, swap it to put a variable on the left, and eliminate a variable by binding it and substituting it everywhere else. The occurs check makes X = f(X) fail; switched off, X is bound to a term containing itself, as in Prolog's =/2."
    >
      <div className="grid gap-4 text-sm md:grid-cols-2">
        <div>
          <div className="mb-1 text-xs text-muted-foreground">equations still to solve (first is next)</div>
          {s.pending.length === 0 ? (
            <div className="text-muted-foreground">none</div>
          ) : (
            <ol className="flex flex-col gap-1 font-mono">
              {s.pending.map((e, i) => (
                <li key={i} className={cn(i === 0 && s.status === 'running' && 'font-semibold')}>
                  {eq(e)}
                </li>
              ))}
            </ol>
          )}
          <div className="mt-3 mb-1 text-xs text-muted-foreground">solved bindings</div>
          <div className="font-mono">{s.solved.length ? bindings(s.solved) : '{}'}</div>
        </div>
        <div className={cn('font-prose text-[15px] leading-snug', failed && 'font-semibold')}>
          <div className="mb-1 font-sans text-xs text-muted-foreground">step {t}</div>
          {note(s, start)}
        </div>
      </div>
    </FigureFrame>
  )
}
