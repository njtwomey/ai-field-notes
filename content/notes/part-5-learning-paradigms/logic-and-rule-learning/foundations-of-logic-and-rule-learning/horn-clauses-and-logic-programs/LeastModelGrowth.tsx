import { useEffect, useMemo, useState, type KeyboardEvent } from 'react'
import { MathText } from '@/components/content/MathText'
import { OmaiError } from 'omai-engine/base'
import { parseProgram, type Clause } from 'omai-engine/logic'
import { circularLayout } from 'omai-render/layout'
import { FigureFrame, Player, usePlayback, useTokens, Select } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramSpec, Tone } from '@/components/diagram/types'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import { cn } from '@/lib/utils'
import { showBindings, showClause } from '../../_shared/prolog-text'
import { herbrandBaseSize, leastHerbrandModel, type DerivedFact } from '../_shared/least-model'

const PRESETS = {
  family: {
    label: 'family: grandparent and ancestor',
    program: `% Facts: who is a parent of whom.
parent(ann, bob).
parent(bob, cid).
parent(bob, dee).
parent(cid, eve).

% Rules.
grandparent(X, Z) :- parent(X, Y), parent(Y, Z).
ancestor(X, Y) :- parent(X, Y).
ancestor(X, Z) :- parent(X, Y), ancestor(Y, Z).`,
  },
  cousins: {
    label: 'family: siblings and cousins',
    program: `parent(ann, bob).
parent(ann, cat).
parent(bob, dan).
parent(cat, eli).

sibling(X, Y) :- parent(P, X), parent(P, Y), X \\= Y.
cousin(X, Y) :- parent(P, X), parent(Q, Y), sibling(P, Q).`,
  },
  cycle: {
    label: 'paths in a graph with a cycle',
    program: `edge(a, b).
edge(b, c).
edge(c, d).
edge(d, a).

% On this cycle Prolog's depth-first search for path(a, e) never ends; forward chaining stops after 5 rounds.
path(X, Y) :- edge(X, Y).
path(X, Y) :- path(X, Z), edge(Z, Y).`,
  },
} as const
type PresetName = keyof typeof PRESETS

type Model =
  | { ok: false; message: string; line?: number; column?: number }
  | {
      ok: true
      clauses: readonly Clause[]
      facts: readonly DerivedFact[]
      rounds: number
      fixpoint: boolean
      error: string | null
      base: number
      constants: string[]
    }

const MODELS = new Map<string, Model>()
/** The model of a program text, computed once per text (rounds and facts bounded: 30 rounds, 600 facts). */
function modelOf(source: string): Model {
  const cached = MODELS.get(source)
  if (cached) return cached
  const m = compute(source)
  if (MODELS.size >= 20) MODELS.clear()
  MODELS.set(source, m)
  return m
}

function compute(source: string): Model {
  let clauses: readonly Clause[]
  try {
    clauses = parseProgram(source).clauses
  } catch (e) {
    // omai-engine reports a syntax error with its character offset; the line and column are counted from it.
    const offset = e instanceof OmaiError ? e.details.offset : undefined
    if (typeof offset !== 'number') throw e
    const before = source.slice(0, offset)
    const message = e instanceof Error ? e.message : String(e)
    return { ok: false, message, line: before.split('\n').length, column: offset - before.lastIndexOf('\n') }
  }
  const m = leastHerbrandModel(clauses, { maxRounds: 30, maxFacts: 600 })
  const hb = herbrandBaseSize(clauses)
  return { ok: true, clauses, ...m, base: hb.size, constants: hb.constants }
}

const args = (f: DerivedFact) => (f.term.kind === 'compound' ? f.term.args : [])
const name = (f: DerivedFact) => (f.term.kind === 'compound' ? f.term.functor : f.text)
const constantName = (t: DerivedFact['term']) => (t.kind === 'atom' ? t.name : t.kind === 'num' ? String(t.value) : '')

/** Positions of the constants: layered by the first binary relation when it has no cycle, else on a circle. */
function placeConstants(constants: string[], facts: readonly DerivedFact[]): Record<string, { x: number; y: number }> {
  const base = facts.find((f) => f.round === 1 && args(f).length === 2)
  const edges = base
    ? facts
        .filter((f) => f.round === 1 && name(f) === name(base))
        .map((f) => args(f).map(constantName) as [string, string])
    : []
  const depth: Record<string, number> = Object.fromEntries(constants.map((c) => [c, 0]))
  let acyclic = true
  for (let pass = 0; pass <= constants.length; pass++) {
    let changed = false
    for (const [a, b] of edges)
      if (depth[b] < depth[a] + 1) {
        depth[b] = depth[a] + 1
        changed = true
      }
    if (!changed) break
    if (pass === constants.length) acyclic = false
  }
  if (!acyclic || edges.length === 0) {
    // Grid units: nodes 1.5 by 0.8 on a circle of radius at least 1.6 (the diagram is fitted to its nodes, so the
    // layout's offset does not matter).
    const ring = circularLayout(
      { nodes: constants.map((id) => ({ id, width: 1.5, height: 0.8 })), edges: [] },
      { radius: Math.max(1.6, constants.length * 0.45), margin: 0 },
    )
    return Object.fromEntries(constants.map((c) => [c, { x: ring.nodes[c].x, y: ring.nodes[c].y }]))
  }
  const levels = new Map<number, string[]>()
  for (const c of constants) levels.set(depth[c], [...(levels.get(depth[c]) ?? []), c])
  const out: Record<string, { x: number; y: number }> = {}
  for (const [d, cs] of levels) cs.forEach((c, i) => (out[c] = { x: (i - (cs.length - 1) / 2) * 2.6, y: d * 2 }))
  return out
}

/** Forward chaining: the least Herbrand model of a program, built one application of T_P at a time. */
export function LeastModelGrowth() {
  const tokens = useTokens()
  const [preset, setPreset] = useState<PresetName>('family')
  const [source, setSource] = useState<string>(PRESETS.family.program)
  const [committed, setCommitted] = useState<string>(PRESETS.family.program)
  const [selected, setSelected] = useState<number | null>(null)

  const model = modelOf(committed)
  const facts = model.ok ? model.facts : []
  const last = model.ok ? model.rounds + (model.fixpoint ? 1 : 0) : 0
  // One position per round, from T_P ↑ 0 = ∅; a new program goes back to round 0.
  const playback = usePlayback(last + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [committed, pause, seek])
  const commit = (src: string) => {
    setCommitted(src)
    setSelected(null)
  }
  const pick = (p: PresetName) => {
    setPreset(p)
    setSource(PRESETS[p].program)
    commit(PRESETS[p].program)
  }
  const onEditorKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
      e.preventDefault()
      commit(source)
    }
  }

  const t = Math.min(playback.frame, last)
  const visible = useMemo(() => facts.filter((f) => f.round <= t), [facts, t])
  const predicates = useMemo(() => [...new Set(facts.filter((f) => args(f).length === 2).map(name))], [facts])
  const tone = (p: string): Tone => {
    const k = predicates.indexOf(p)
    return k >= 0 && k < 3 ? k : 'neutral'
  }
  const chosen = selected !== null && facts[selected] && facts[selected].round <= t ? facts[selected] : null

  const spec: DiagramSpec | null = useMemo(() => {
    if (!model.ok || model.constants.length === 0) return null
    const pos = placeConstants(model.constants, facts)
    const involved = new Set(chosen ? args(chosen).map(constantName) : [])
    const edges: DiagramEdge[] = visible
      .filter((f) => args(f).length === 2)
      .map((f) => {
        const [a, b] = args(f).map(constantName)
        const k = predicates.indexOf(name(f))
        return {
          from: a,
          to: b,
          route: k === 0 ? ('straight' as const) : ('curve' as const),
          bend: k === 0 ? undefined : 0.5 + 0.45 * k,
          tone: k >= 0 && k < 3 ? k : ('neutral' as const),
          dashed: k > 0,
          state: f.round === t ? ('active' as const) : ('done' as const),
          highlight: chosen === f,
        }
      })
    return {
      unit: 40,
      nodes: model.constants.map((c) => ({
        id: c,
        x: pos[c].x,
        y: pos[c].y,
        shape: 'pill' as const,
        w: 1.5,
        h: 0.8,
        label: c,
        tone: 'ink' as const,
        highlight: involved.has(c),
      })),
      edges,
    }
  }, [model, facts, visible, predicates, chosen, t])

  const byRound = new Map<number, { f: DerivedFact; i: number }[]>()
  facts.forEach((f, i) => {
    if (f.round <= t) byRound.set(f.round, [...(byRound.get(f.round) ?? []), { f, i }])
  })
  const newNow = facts.filter((f) => f.round === t).length
  const SLOTS = [tokens.tab0, tokens.tab1, tokens.tab2]
  const colour = (p: string) => {
    const k = tone(p)
    return typeof k === 'number' ? SLOTS[k] : undefined
  }
  const syntaxError = model.ok
    ? null
    : `${model.message}${model.line !== undefined ? ` (line ${model.line}${model.column !== undefined ? `, column ${model.column}` : ''})` : ''}`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="The least Herbrand model, one round at a time"
      playback={playback}
      controls={
        <>
          <Select
            label="program"
            value={preset}
            onChange={pick}
            options={(Object.keys(PRESETS) as PresetName[]).map((k) => ({ value: k, label: PRESETS[k].label }))}
          />
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(k) => {
                const r = Math.min(k, last)
                return r === 0 ? 'round: $T_P \\uparrow 0 = \\emptyset$' : `round: $T_P \\uparrow$ ${r}`
              }}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'facts in $T_P \\uparrow$ round', value: visible.length },
        { label: 'new this round', value: t === 0 ? 0 : newNow },
        { label: 'Herbrand base', value: model.ok ? model.base : '—' },
        {
          label: 'status',
          value:
            !model.ok || model.error
              ? 'stopped'
              : t === last && model.fixpoint
                ? 'fixpoint: the least model'
                : 'growing',
        },
      ]}
      caption="Choose a program, or edit it and press Run. Round 0 is the empty interpretation. Each round applies every rule to the facts known before it and adds the instances of the rule heads whose bodies are all known facts. The diagram draws the constants and the facts of two-place predicates as arrows; the first relation is solid and derived relations are curved and dashed, with this round's facts emphasised. Click a fact to see the clause, the substitution and the earlier facts that derived it. The run stops when a round adds nothing: that set is the least Herbrand model."
    >
      <div className="mb-3 grid gap-3 text-left md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div className="flex flex-col gap-2">
          <Textarea
            value={source}
            onChange={(e) => setSource(e.target.value)}
            onKeyDown={onEditorKey}
            aria-label="logic program"
            spellCheck={false}
            rows={12}
            className="font-mono text-xs"
          />
          <div className="flex items-center gap-2">
            <Button size="sm" variant={source !== committed ? 'default' : 'outline'} onClick={() => commit(source)}>
              Run (⌘↵)
            </Button>
            {syntaxError && <span className="text-xs text-destructive">{syntaxError}</span>}
            {model.ok && model.error && <span className="text-xs text-destructive">{model.error}</span>}
          </div>
        </div>
        <div className="flex max-h-80 flex-col gap-2 overflow-y-auto text-xs">
          {t === 0 && (
            <div className="text-muted-foreground">
              Round 0: no facts yet. Step forward to apply <MathText text="$T_P$" />.
            </div>
          )}
          {model.ok && model.fixpoint && t > model.rounds && (
            <div className="font-semibold">
              Round {t}: <MathText text="$T_P$" /> adds nothing new, so{' '}
              <MathText text={`$T_P \\uparrow ${model.rounds}$`} /> is a fixpoint: the least Herbrand model.
            </div>
          )}
          {[...byRound.entries()].map(([r, list]) => (
            <div key={r}>
              <div className="mb-0.5 text-muted-foreground">
                round {r}: {r === 1 ? 'the facts of the program' : `${list.length} new from the rules`}
              </div>
              <div className="flex flex-wrap gap-1">
                {list.map(({ f, i }) => (
                  <button
                    key={i}
                    type="button"
                    onClick={() => setSelected(selected === i ? null : i)}
                    className={cn(
                      'rounded border px-1.5 py-0.5 font-mono',
                      r === t && 'font-semibold',
                      selected === i && 'bg-muted',
                    )}
                    style={{ borderColor: colour(name(f)) }}
                  >
                    {f.text}
                  </button>
                ))}
              </div>
            </div>
          ))}
          {chosen && model.ok && (
            <div className="mt-1 rounded border p-2">
              <div className="font-mono font-semibold">{chosen.text}</div>
              {chosen.premises.length === 0 ? (
                <div>a fact of the program (clause {chosen.clause + 1})</div>
              ) : (
                <>
                  <div>
                    clause {chosen.clause + 1}:{' '}
                    <span className="font-mono">{showClause(model.clauses[chosen.clause])}</span>
                  </div>
                  <div>
                    substitution: <span className="font-mono">{showBindings(chosen.substitution)}</span>
                  </div>
                  <div>
                    from: <span className="font-mono">{chosen.premises.map((p) => facts[p].text).join(', ')}</span>{' '}
                    (rounds {chosen.premises.map((p) => facts[p].round).join(', ')})
                  </div>
                </>
              )}
            </div>
          )}
        </div>
      </div>
      {spec ? (
        <Diagram
          spec={spec}
          ariaLabel="The constants of the program, with arrows for the two-place facts derived so far"
        />
      ) : (
        <p className="text-sm text-muted-foreground">No constants to draw.</p>
      )}
    </FigureFrame>
  )
}
