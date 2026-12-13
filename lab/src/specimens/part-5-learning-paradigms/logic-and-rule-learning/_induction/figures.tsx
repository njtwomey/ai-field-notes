/**
 * Showcase: FOIL. Background facts (a family tree), positive and negative examples of a target relation (clickable
 * cells), and omai-engine's `foilAlgorithm` stepped: the clause growing literal by literal, the best candidate literals
 * with their FOIL gain, the examples the clause covers (found by running it with the engine's Prolog, `solve`), and
 * the learned program, which the Prolog engine then runs on a query.
 */
import { useEffect, useMemo, useState } from 'react'
import { clauseToString, solve } from 'omai-engine/logic'
import { foilAlgorithm, foilClause, type FoilCandidate, type FoilLiteral } from 'omai-engine/logic/ilp'
import { structure, type StructureEdge, type StructureNode } from 'omai-engine/scene'
import { iterate } from 'omai-engine/trace'
import { FigureFrame, Player, StructureView, usePlayback, useTokens, Select } from 'omai-render/react'

type Task = {
  label: string
  target: string
  people: readonly string[]
  female?: readonly string[]
  parents: readonly (readonly [string, string])[]
  /** The relation to learn, as Prolog over `parent/2` (and `female/1`), used for the default examples. */
  truth: string
  queries: readonly string[]
  note: string
}

const SMALL: Task['parents'] = [
  ['ann', 'mary'],
  ['ann', 'tom'],
  ['tom', 'eve'],
  ['tom', 'ian'],
]
const LARGE: Task['parents'] = [
  ['george', 'bob'],
  ['george', 'liz'],
  ['mum', 'bob'],
  ['mum', 'liz'],
  ['bob', 'ann'],
  ['bob', 'pat'],
  ['liz', 'kim'],
  ['pat', 'jim'],
  ['pat', 'sue'],
  ['kim', 'tim'],
]
const LARGE_PEOPLE = ['george', 'mum', 'bob', 'liz', 'ann', 'pat', 'kim', 'jim', 'sue', 'tim']

const TASKS = {
  daughter: {
    label: 'daughter (Lavrač and Džeroski)',
    target: 'daughter',
    people: ['ann', 'mary', 'tom', 'eve', 'ian'],
    female: ['ann', 'mary', 'eve'],
    parents: SMALL,
    truth: 'target(X, Y) :- female(X), parent(Y, X).',
    queries: ['daughter(D, tom)', 'daughter(mary, P)'],
    note: 'daughter(X, Y): X is a daughter of Y. Background: parent/2 and female/1.',
  },
  grandparent: {
    label: 'grandparent',
    target: 'grandparent',
    people: LARGE_PEOPLE,
    parents: LARGE,
    truth: 'target(X, Z) :- parent(X, Y), parent(Y, Z).',
    queries: ['grandparent(george, G)', 'grandparent(G, jim)'],
    note: 'grandparent(X, Z): X is a grandparent of Z. Background: parent/2. FOIL must invent the middle person.',
  },
  ancestor: {
    label: 'ancestor (recursive)',
    target: 'ancestor',
    people: LARGE_PEOPLE,
    parents: LARGE,
    truth: 'target(X, Y) :- parent(X, Y).\ntarget(X, Y) :- parent(X, Z), target(Z, Y).',
    queries: ['ancestor(george, D)', 'ancestor(A, tim)'],
    note: 'ancestor(X, Y): a recursive relation. FOIL may use ancestor in a body, read off the positive examples.',
  },
} satisfies Record<string, Task>
type TaskName = keyof typeof TASKS
const TASK_OPTIONS = (Object.keys(TASKS) as TaskName[]).map((value) => ({ value, label: TASKS[value].label }))

type Label = '+' | '-' | '·'
const NEXT: Record<Label, Label> = { '+': '-', '-': '·', '·': '+' }

const backgroundOf = (task: Task) =>
  [...task.parents.map(([p, c]) => `parent(${p}, ${c}).`), ...(task.female ?? []).map((f) => `female(${f}).`)].join(
    '\n',
  )

/** The pairs (A, B) a query over A and B proves, as "a,b" keys (the engine's Prolog). */
function provedPairs(program: string, query: string): Set<string> {
  const r = solve(program, query, { maxSteps: 200_000 })
  const name = (t: unknown) => (t as { name?: string } | undefined)?.name ?? ''
  return new Set(r.answers.map((a) => `${name(a.bindings['A'])},${name(a.bindings['B'])}`))
}

/** The default labels: the true relation positive, every other pair negative (the closed world). */
function defaultLabels(task: Task): Record<string, Label> {
  const truth = provedPairs(`${backgroundOf(task)}\n${task.truth}`, 'target(A, B)')
  const out: Record<string, Label> = {}
  for (const x of task.people) for (const y of task.people) out[`${x},${y}`] = truth.has(`${x},${y}`) ? '+' : '-'
  return out
}

const letter = (i: number) => (i < 26 ? String.fromCharCode(65 + i) : `V${i}`)
const literalText = (l: FoilLiteral) => `${l.negated ? '\\+' : ''}${l.predicate}(${l.args.map(letter).join(', ')})`
const fmtGain = (g: number) => (Number.isFinite(g) ? g.toFixed(2) : '−∞')

/** One FOIL step, copied out of the engine's state (which the algorithm updates in place). */
type Step = {
  t: number
  status: 'running' | 'done' | 'stuck'
  kind: 'start' | 'literal' | 'clause' | 'stuck'
  clauses: (readonly FoilLiteral[])[]
  body: readonly FoilLiteral[]
  positiveTuples: number
  negativeTuples: number
  uncovered: number
  best: readonly FoilCandidate[]
}

function explain(s: Step, target: string, covered: { pos: number; neg: number }): string {
  const clause = (body: readonly FoilLiteral[]) => clauseToString(foilClause(target, 2, body))
  switch (s.kind) {
    case 'start':
      return `Step 0: the first clause is ${clause([])} with an empty body: it covers every positive and every negative example. FOIL now adds literals, one per step, until no negative is covered.`
    case 'literal': {
      const chosen = s.body[s.body.length - 1]
      return `Step ${s.t}: add ${chosen ? literalText(chosen) : ''}, the literal of highest FOIL gain (${fmtGain(s.best[0]?.gain ?? Number.NaN)}): the clause now covers ${covered.pos} positive and ${covered.neg} negative examples${s.negativeTuples === 0 ? ', none negative, so it is finished' : ''}.`
    }
    case 'clause':
      return `Step ${s.t}: learned ${clause(s.clauses[s.clauses.length - 1] ?? [])}. ${s.uncovered ? `${s.uncovered} positive example${s.uncovered === 1 ? '' : 's'} remain, so FOIL starts a new clause.` : 'None remain: the definition is complete.'}`
    case 'stuck':
      return `Step ${s.t}: FOIL stops: no literal has positive gain, or the clause or theory reached its size limit.`
  }
}

export function FoilShowcase() {
  const tk = useTokens()
  const [taskName, setTaskName] = useState<TaskName>('daughter')
  const task: Task = TASKS[taskName]
  const [labels, setLabels] = useState<Record<string, Label>>(() => defaultLabels(TASKS.daughter))
  const [hoverCandidate, setHoverCandidate] = useState<FoilCandidate | null>(null)
  const [hoverPair, setHoverPair] = useState<[string, string] | null>(null)
  const [query, setQuery] = useState<string>(TASKS.daughter.queries[0])

  const pickTask = (name: TaskName) => {
    setTaskName(name)
    setLabels(defaultLabels(TASKS[name]))
    setQuery(TASKS[name].queries[0])
  }

  const background = useMemo(() => backgroundOf(task), [task])
  const learned = useMemo(() => {
    const pairs = Object.entries(labels)
    const tuples = (l: Label) => pairs.filter(([, v]) => v === l).map(([k]) => k.split(','))
    const positive = tuples('+')
    const negative = tuples('-')
    if (positive.length === 0) return { ok: false as const, message: 'Mark at least one positive example.' }
    const algorithm = foilAlgorithm(
      {
        target: task.target,
        arity: 2,
        positive,
        negative,
        background: { parent: task.parents, ...(task.female ? { female: task.female.map((f) => [f]) } : {}) },
      },
      // The target may appear in a body (over bound variables, read off the positive examples): ancestor needs it.
      { recursion: true },
    )
    const steps: Step[] = []
    for (const { t, state } of iterate(algorithm, { maxSteps: 60 })) {
      steps.push({
        t,
        status: state.status,
        kind: state.event?.kind ?? 'start',
        clauses: [...state.clauses],
        body: state.body,
        positiveTuples: state.positiveTuples,
        negativeTuples: state.negativeTuples,
        uncovered: state.uncovered,
        best: state.event?.best ?? [],
      })
    }
    // Clause bodies are run by the engine's Prolog with the positive examples as the target relation (as FOIL reads a
    // recursive literal), so each covers exactly the examples FOIL counts.
    const facts = positive.map(([a, b]) => `${task.target}(${a}, ${b}).`).join('\n')
    return { ok: true as const, steps, program: `${background}\n${facts}`, positive, negative }
  }, [labels, background, task])

  const steps = learned.ok ? learned.steps : []
  const playback = usePlayback(Math.max(1, steps.length), { fps: 2 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [learned, pause, seek])
  const last = Math.max(0, steps.length - 1)
  const t = Math.min(playback.frame, last)
  const s = steps[t] as Step | undefined
  const final = steps[last] as Step | undefined
  const clauseText = (body: readonly FoilLiteral[]) => clauseToString(foilClause(task.target, 2, body))
  const program = (s?.clauses ?? []).map(clauseText).join('\n')
  const finalProgram = (final?.clauses ?? []).map(clauseText).join('\n')

  /** The example pairs a clause body covers (an empty body covers every pair). */
  const coverOf = useMemo(() => {
    const cache = new Map<string, Set<string>>()
    return (body: readonly FoilLiteral[]): Set<string> => {
      if (!learned.ok) return new Set()
      const text = body.map(literalText).join(', ')
      const hit = cache.get(text)
      if (hit) return hit
      const all = new Set(Object.keys(labels))
      const out = body.length ? provedPairs(`${learned.program}\ncovered__(A, B) :- ${text}.`, 'covered__(A, B)') : all
      cache.set(text, out)
      return out
    }
  }, [learned, labels])
  // Which examples to mark as covered: a hovered candidate's, else the clause being grown.
  const covered = useMemo(() => {
    if (!s || (s.status !== 'running' && s.kind !== 'literal')) return new Set<string>()
    return coverOf(hoverCandidate ? [...s.body, hoverCandidate.literal] : s.body)
  }, [s, hoverCandidate, coverOf])
  const done = useMemo(() => {
    const out = new Set<string>()
    for (const c of s?.clauses ?? []) for (const k of coverOf(c)) if (labels[k] === '+') out.add(k)
    return out
  }, [s, coverOf, labels])
  const coveredCount = useMemo(() => {
    let pos = 0
    let neg = 0
    for (const k of covered) {
      if (labels[k] === '+') pos++
      else if (labels[k] === '-') neg++
    }
    return { pos, neg }
  }, [covered, labels])

  const graph = useMemo(() => {
    const female = new Set(task.female ?? [])
    const lit = new Set(hoverPair ?? [])
    const nodes: StructureNode[] = task.people.map((p) => ({
      id: p,
      label: p,
      role: 'other',
      look: {
        shape: 'rect',
        // Scene paints are theme tokens, resolved per colour mode by StructureView.
        ...(female.has(p) ? { fill: 'tab4' as const, fillOpacity: 0.35 } : {}),
        ...(lit.has(p) ? { stroke: 'tab0' as const, strokeWidth: 2.5 } : {}),
      },
    }))
    const edges: StructureEdge[] = task.parents.map(([from, to]) => ({ from, to, directed: true }))
    return structure('graph', nodes, edges, { direction: 'down' })
  }, [task, hoverPair])

  const answers = useMemo(() => {
    if (!finalProgram) return { message: 'Nothing learned yet.', answers: [] as readonly string[] }
    try {
      const r = solve(`${background}\n${finalProgram}`, query, { maxSteps: 20_000 })
      const message =
        r.status === 'success'
          ? `${r.answers.length} answer${r.answers.length === 1 ? '' : 's'}${r.exhausted ? '' : ' (search cut short)'}`
          : r.status === 'failure'
            ? 'no'
            : r.status
      return { message, answers: r.answers.map((a) => a.text || 'yes') }
    } catch (e) {
      return { message: (e as Error).message, answers: [] as readonly string[] }
    }
  }, [background, finalProgram, query])

  const posColor = tk.tab2
  const negColor = tk.tab7
  const candidates = s?.kind === 'literal' || s?.kind === 'stuck' ? s.best : []
  const chosen = s?.kind === 'literal' ? s.body[s.body.length - 1] : undefined
  const chosenText = chosen ? literalText(chosen) : null
  const button = 'rounded-md border border-input px-2.5 py-1 text-xs hover:bg-muted'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning rules from examples: FOIL"
      purpose="FOIL learns a Prolog definition of a relation from facts and examples: it grows one clause at a time, adding the literal with the highest information gain until the clause covers no negative example, then removes the positives it covers and starts the next clause."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="task" value={taskName} onChange={pickTask} options={TASK_OPTIONS} />
            <button type="button" className={button} onClick={() => setLabels(defaultLabels(task))}>
              Reset examples
            </button>
          </div>
          <Player controller={playback} stamp={(p) => `FOIL step ${Math.min(p, last)} of ${last}`} />
        </div>
      }
      readouts={
        s
          ? [
              { label: 'positive tuples p', value: String(s.positiveTuples) },
              { label: 'negative tuples n', value: String(s.negativeTuples) },
              { label: 'examples covered (+ / −)', value: `${coveredCount.pos} / ${coveredCount.neg}` },
              { label: 'positives left', value: String(s.uncovered) },
              { label: 'clauses', value: String(s.clauses.length) },
            ]
          : []
      }
      caption={
        <>
          {task.note} Each cell of the grid is a pair (row X, column Y) of the target relation: + a positive example, −
          a negative, · unused. Click a cell to cycle it (+ → − → · → +); by default the true relation is positive and
          every other pair negative (the closed world). Play or step FOIL from step 0. Filled cells are the examples the
          clause being grown covers; ✓ marks positives covered by clauses already learned. The table lists the best
          literals FOIL weighed at this step (the engine keeps five) with p and n (positive and negative tuples, i.e.
          bindings of the clause&apos;s variables, after adding it) and the gain t · (log₂ p₁/(p₁+n₁) − log₂
          p₀/(p₀+n₀)); the chosen one is bold, and hovering a row shows what it would cover. New variables (C, D, …)
          range over the people in the facts; the target may appear in a body, read off the positive examples. The
          learned program is run by the engine&apos;s Prolog on the query at the bottom right.
        </>
      }
    >
      <div className="mb-3 flex flex-col gap-2 text-left">
        <div className="font-prose text-[15px] leading-snug">
          {learned.ok && s ? explain(s, task.target, coveredCount) : learned.ok ? '' : learned.message}
        </div>
        <div className="font-mono text-sm">
          <span className="text-muted-foreground">growing: </span>
          {s?.status !== 'running' ? <span className="text-muted-foreground">(finished)</span> : clauseText(s.body)}
        </div>
        <div className="font-mono text-sm">
          <span className="text-muted-foreground">learned so far: </span>
          {program ? (
            <pre className="mt-0.5 whitespace-pre-wrap">{program}</pre>
          ) : (
            <span className="text-muted-foreground">nothing yet</span>
          )}
        </div>
      </div>
      <div className="grid gap-3 md:grid-cols-[1fr_1.1fr]">
        <div className="flex flex-col gap-1 overflow-auto text-xs">
          <div className="text-muted-foreground">examples of {task.target}(X, Y): rows X, columns Y</div>
          <table className="w-auto border-collapse self-start font-mono">
            <thead>
              <tr>
                <th />
                {task.people.map((y) => (
                  <th key={y} className="px-0.5 pb-1 text-[10px] font-normal text-muted-foreground">
                    <div className="w-6 truncate" title={y}>
                      {y}
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {task.people.map((x) => (
                <tr key={x}>
                  <th className="pr-1 text-right text-[10px] font-normal text-muted-foreground">{x}</th>
                  {task.people.map((y) => {
                    const k = `${x},${y}`
                    const l = labels[k] ?? '·'
                    const color = l === '+' ? posColor : l === '-' ? negColor : undefined
                    const on = covered.has(k) && l !== '·'
                    return (
                      <td key={y} className="p-px">
                        <button
                          type="button"
                          aria-label={`${task.target}(${x}, ${y}): ${l === '+' ? 'positive' : l === '-' ? 'negative' : 'unused'}`}
                          className="flex size-6 items-center justify-center rounded border text-[11px]"
                          style={{
                            borderColor: color ?? 'var(--border)',
                            background: on && color ? color : undefined,
                            color: on ? 'var(--background)' : color,
                          }}
                          onClick={() => setLabels({ ...labels, [k]: NEXT[l] })}
                          onMouseEnter={() => setHoverPair([x, y])}
                          onMouseLeave={() => setHoverPair(null)}
                        >
                          {done.has(k) && !on ? '✓' : l === '-' ? '−' : l}
                        </button>
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="min-h-56">
          <StructureView structure={graph} layout="layered" frame={false} details={false} zoomControls={false} />
        </div>
        <div className="overflow-auto text-xs" onMouseLeave={() => setHoverCandidate(null)}>
          <div className="mb-1 text-muted-foreground">
            {candidates.length
              ? `best candidate literals at step ${t} (${candidates.length}), best first`
              : 'no candidates scored at this step'}
          </div>
          {candidates.length > 0 && (
            <table className="w-full border-collapse tabular-nums">
              <thead>
                <tr className="border-b text-left text-muted-foreground">
                  <th className="px-2 py-0.5 font-normal">literal</th>
                  <th className="px-2 py-0.5 font-normal">p</th>
                  <th className="px-2 py-0.5 font-normal">n</th>
                  <th className="px-2 py-0.5 font-normal">gain</th>
                </tr>
              </thead>
              <tbody>
                {candidates.map((c) => {
                  const text = literalText(c.literal)
                  return (
                    <tr
                      key={text}
                      className={`border-b border-border/40 hover:bg-muted${text === chosenText ? 'font-semibold' : ''}`}
                      onMouseEnter={() => setHoverCandidate(c)}
                    >
                      <td className="px-2 py-0.5 font-mono">{text}</td>
                      <td className="px-2 py-0.5">{c.positive}</td>
                      <td className="px-2 py-0.5">{c.negative}</td>
                      <td className="px-2 py-0.5">{fmtGain(c.gain)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
        </div>
        <div className="flex flex-col gap-2 overflow-auto text-xs">
          <div className="text-muted-foreground">
            the learned program (after the last step), run by the Prolog engine
          </div>
          <pre className="font-mono text-sm whitespace-pre-wrap">{finalProgram || '(nothing learned)'}</pre>
          <label className="flex flex-col gap-1">
            <span className="text-muted-foreground">query (?-)</span>
            <input
              aria-label="query for the learned program"
              className="h-8 rounded-md border border-input bg-transparent px-2 font-mono text-sm"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>
          <div className="flex flex-wrap gap-1.5">
            {task.queries.map((q) => (
              <button key={q} type="button" className={`${button} font-mono`} onClick={() => setQuery(q)}>
                ?- {q}
              </button>
            ))}
          </div>
          <span className="text-xs text-muted-foreground">{answers.message}</span>
          <ol className="font-mono">
            {answers.answers.slice(0, 20).map((a, i) => (
              <li key={i}>{a}</li>
            ))}
          </ol>
        </div>
      </div>
    </FigureFrame>
  )
}
