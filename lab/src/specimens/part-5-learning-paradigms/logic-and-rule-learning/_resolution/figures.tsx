/**
 * Showcase: Prolog. A program and a query are run by omai-engine's `sldAlgorithm` (SLD resolution, depth first with
 * backtracking, the SLD tree recorded) and stepped with `iterate`, keeping what each step did; the tree grows by one
 * node per resolvent. The figure plays the tree from the query (step 0): a step adds one node (a clause used, a
 * built-in run, an alternative resumed) or closes one (a success, a failure). The lab only lays the tree out and
 * colours it by status.
 */
import { useEffect, useMemo, useState } from 'react'
import {
  clauseToString,
  consult,
  listItems,
  sldAlgorithm,
  solve,
  termToString,
  type Answer,
  type Database,
  type SldEvent,
  type SolveResult,
  type Term,
} from 'omai-engine/logic'
import { structure, type StructureEdge, type StructureNode } from 'omai-engine/scene'
import { iterate } from 'omai-engine/trace'
import { tidyTree } from 'omai-render/layout'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  StructureView,
  useParams,
  usePlayback,
  Select,
} from 'omai-render/react'
import { PRESETS, type PresetName } from './programs'

/** Steps drawn by default; the reader can raise it (a longer search is finished without drawing, with a note). */
const DRAWN_STEPS = 1200
const MAX_DEPTH = 60
/** Steps allowed when a search too long to draw is finished without a trace (e.g. Einstein's puzzle). */
const FULL_STEPS = 400_000
const FULL_DEPTH = 2000
/** Above this many nodes the tree draws dots without labels. */
const LABELLED_NODES = 40

const clip = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1)}…` : s)
const BUTTON =
  'inline-flex h-8 items-center rounded-md border border-border px-3 text-sm font-medium transition-colors hover:bg-muted'

type NodeKind = 'goal' | 'success' | 'failure' | 'error'
type NodeStatus = 'open' | 'expanded' | 'success' | 'failure' | 'error'

/** Palette slot per status (none: ink). */
const STATUS_SLOT: Record<NodeStatus, 'tab2' | 'tab7' | null> = {
  open: null,
  expanded: null,
  success: 'tab2',
  failure: 'tab7',
  error: 'tab7',
}
const STATUS_TEXT: Record<NodeStatus, string> = {
  open: 'open: its first goal is next',
  expanded: 'expanded',
  success: 'success: no goals left',
  failure: 'failure',
  error: 'error',
}

/** A node of the recorded tree, with the step that made it and the step that closed it (a success or failure). */
type TreeNode = {
  id: number
  parent: number | null
  goals: string
  via: string
  kind: NodeKind
  depth: number
  created: number
  closed: number | null
}

/** What one step did and the counters after it. */
type Step = {
  t: number
  events: readonly SldEvent[]
  answers: number
  choicepoints: number
  depth: number
  inferences: number
  nodes: number
  status: 'running' | 'exhausted' | 'stopped' | 'error'
  error: string
}

/** A node's status as of step t (kinds in the tree are as of the last step). */
function statusAt(n: TreeNode, t: number, hasChildren: boolean): NodeStatus {
  if (n.closed !== null && n.closed <= t && n.kind !== 'goal') return n.kind
  return hasChildren ? 'expanded' : 'open'
}

/** The clause a `via` such as `parent/2 #3` names, written out. */
function clauseOf(db: Database, via: string): string | null {
  const m = /^(.+\/\d+) #(\d+)$/.exec(via)
  if (!m) return null
  const c = db.predicates.get(m[1] ?? '')?.[Number(m[2]) - 1]
  return c === undefined ? null : clauseToString(c)
}

const show = (t: Term | null) => (t === null ? '' : termToString(t))

/** One step in words. */
function explain(step: Step, db: Database, answers: readonly Answer[], query: string): string {
  const t = step.t
  if (t === 0) return `Step 0: the query is the first resolvent: ${query}. Prolog always works on the leftmost goal.`
  if (step.status === 'exhausted')
    return `Step ${t}: no choice points are left: the search is complete with ${step.answers} solution${step.answers === 1 ? '' : 's'}.`
  if (step.status === 'error') return `Step ${t}: error: ${step.error}.`
  if (step.events.length === 0) return `Step ${t}: bookkeeping (a control construct is unfolded); no goal is resolved.`
  return step.events
    .map((e) => {
      const clause = e.via === undefined ? null : clauseOf(db, e.via)
      switch (e.kind) {
        case 'call':
          return `Step ${t}: call ${show(e.goal)}${e.via ? ` with ${e.via}` : ''}${clause ? `, ${clause}` : ''}: the goal unifies with the head and the body replaces it.`
        case 'redo':
          return `Step ${t}: backtrack and retry ${show(e.goal)}${e.via ? ` with ${e.via}` : ''}${clause ? `, ${clause}` : ''}.`
        case 'exit':
          return `Step ${t}: ${show(e.goal)} is proved at depth ${e.depth}.`
        case 'fail':
          return `Step ${t}: ${show(e.goal)} fails at depth ${e.depth}. Prolog backtracks to the most recent choice point.`
        case 'solution':
          return `Step ${t}: no goals left, so the query is proved: ${answers[step.answers - 1]?.text ?? e.via ?? ''}. Prolog then backtracks to look for more.`
        case 'cut':
          return `Step ${t}: cut: the choice points made since ${show(e.goal) || 'the clause'} was called are removed.`
        case 'exception':
          return `Step ${t}: exception ${show(e.goal)}.`
        case 'depth':
          return `Step ${t}: ${show(e.goal)} is cut off at the depth limit (${MAX_DEPTH}).`
      }
      return ''
    })
    .join(' ')
}

type Run =
  | { ok: false; message: string }
  | {
      ok: true
      db: Database
      steps: Step[]
      nodes: TreeNode[]
      answers: readonly Answer[]
      message: string
      /** The whole search, run without a trace, when the drawn part stopped at the step limit. */
      full: SolveResult | null
    }

function runQuery(source: string, queryText: string, drawn: number): Run {
  let db: Database
  try {
    db = consult(source)
  } catch (e) {
    return { ok: false, message: `program: ${(e as Error).message}` }
  }
  let algorithm
  try {
    algorithm = sldAlgorithm(db, queryText, { recordTree: true, maxDepth: MAX_DEPTH })
  } catch (e) {
    return { ok: false, message: `query: ${(e as Error).message}` }
  }
  // The machine's state is updated in place: copy what each step did, and note when each node was made and closed.
  const steps: Step[] = []
  const nodes: TreeNode[] = []
  let answers: readonly Answer[] = []
  for (const { t, state } of iterate(algorithm, { maxSteps: drawn })) {
    const tree = state.tree ?? []
    for (let i = nodes.length; i < tree.length; i++) {
      const n = tree[i]
      if (n === undefined) continue
      const parentDepth = n.parent === null ? -1 : (nodes[n.parent]?.depth ?? 0)
      nodes.push({
        id: n.id,
        parent: n.parent,
        goals: n.goals,
        via: n.via,
        kind: 'goal',
        depth: parentDepth + 1,
        created: t,
        closed: null,
      })
    }
    tree.forEach((n, i) => {
      const node = nodes[i]
      if (node !== undefined && node.closed === null && n.kind !== 'goal') {
        node.kind = n.kind
        node.closed = t
      }
    })
    answers = [...state.answers]
    steps.push({
      t,
      events: [...state.events],
      answers: state.answers.length,
      choicepoints: state.choicepoints,
      depth: state.depth,
      inferences: state.inferences,
      nodes: tree.length,
      status: state.status,
      error: state.error === null ? '' : termToString(state.error),
    })
  }
  const last = steps[steps.length - 1]
  const n = answers.length
  if (last === undefined) return { ok: false, message: 'The query made no steps.' }
  if (last.status === 'error' || last.status === 'exhausted') {
    const message =
      last.status === 'error'
        ? `Error: ${last.error}`
        : `Search complete: ${n} solution${n === 1 ? '' : 's'} in ${last.t} steps.${steps.some((s) => s.events.some((e) => e.kind === 'depth')) ? ` Some branches were cut off at depth ${MAX_DEPTH}.` : ''}`
    return { ok: true, db, steps, nodes, answers, message, full: null }
  }
  // Too long to draw: the tree shows the first `drawn` steps and the same search is finished without a trace.
  const full = solve(db, queryText, { maxSteps: FULL_STEPS, maxDepth: FULL_DEPTH })
  const m = full.answers.length
  const message =
    full.status === 'error'
      ? `The tree shows the first ${drawn.toLocaleString()} steps. Finishing the search failed: ${termToString(full.error ?? { kind: 'atom', name: 'error' })}`
      : full.status === 'budget'
        ? `The tree shows the first ${drawn.toLocaleString()} steps. The full search stopped at ${FULL_STEPS.toLocaleString()} steps with ${m} solution${m === 1 ? '' : 's'}, unfinished.`
        : `Search longer than the steps drawn: the tree shows the first ${drawn.toLocaleString()} steps (raise “steps drawn” to play further). Run to the end without drawing, the search found ${m} solution${m === 1 ? '' : 's'} in ${full.steps.toLocaleString()} steps.`
  return { ok: true, db, steps, nodes, answers, message, full }
}

/**
 * A solution: as text, except that a binding to a list of compound terms of one arity (a row of houses, h(Colour,
 * Nation, …)) is laid out as a table, one row per term.
 */
function SolutionView({ answer }: { answer: Answer }) {
  const tables = Object.entries(answer.bindings).flatMap(([name, value]) => {
    const items = listItems(value)
    if (items === null || items.length < 2) return []
    const first = items[0]
    if (first === undefined || first.kind !== 'compound') return []
    const rows = items.flatMap((x) =>
      x.kind === 'compound' && x.functor === first.functor && x.args.length === first.args.length ? [x] : [],
    )
    return rows.length === items.length ? [{ name, functor: first.functor, rows }] : []
  })
  if (tables.length === 0) return <>{answer.text}</>
  return (
    <div className="flex flex-col gap-1">
      {tables.map(({ name, functor, rows }) => (
        <div key={name}>
          <div className="text-muted-foreground">
            {name} = [{functor}(…), …]
          </div>
          <table className="mt-0.5 border-collapse">
            <tbody>
              {rows.map((r, i) => (
                <tr key={i} className="border-b border-border last:border-0">
                  <td className="pr-3 text-muted-foreground">{i + 1}</td>
                  {r.args.map((a, j) => (
                    <td key={j} className="pr-3">
                      {termToString(a)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </div>
  )
}

/** The details of one node: how it was reached, the goals left, and its status. */
function NodeDetails({ node, status, db }: { node: TreeNode; status: NodeStatus; db: Database }) {
  const clause = clauseOf(db, node.via)
  return (
    <div className="flex flex-col gap-1.5 text-xs">
      <div className="flex flex-wrap gap-x-4">
        <span className="font-medium">node {node.id}</span>
        <span className="text-muted-foreground">depth {node.depth}</span>
        <span className="text-muted-foreground">made at step {node.created}</span>
        <span>{STATUS_TEXT[status]}</span>
      </div>
      <div>
        <span className="text-muted-foreground">{node.parent === null ? 'query ' : 'how '}</span>
        <span className="font-mono">{node.via}</span>
      </div>
      {clause && (
        <div>
          <span className="text-muted-foreground">clause </span>
          <span className="font-mono">{clause}</span>
        </div>
      )}
      <div>
        <span className="text-muted-foreground">goals left </span>
        <span className="font-mono">{node.goals === '[]' ? '□ (none: a proof)' : node.goals}</span>
      </div>
    </div>
  )
}

const PRESET_OPTIONS = (Object.keys(PRESETS) as PresetName[]).map((k) => ({ value: k, label: PRESETS[k].label }))

export function PrologShowcase() {
  const { values, set } = useParams({ drawn: DRAWN_STEPS })
  const [preset, setPreset] = useState<PresetName>('family')
  const [source, setSource] = useState<string>(PRESETS.family.program)
  const [queryText, setQueryText] = useState<string>(PRESETS.family.queries[0] ?? '')
  const [committed, setCommitted] = useState({ source: PRESETS.family.program, query: PRESETS.family.queries[0] ?? '' })
  const [pinned, setPinned] = useState<number | null>(null)
  const run = useMemo(() => runQuery(committed.source, committed.query, values.drawn), [committed, values.drawn])
  const steps = run.ok ? run.steps : []
  const playback = usePlayback(Math.max(1, steps.length), { fps: 60 })
  const { seek } = playback
  // A new run starts at step 0.
  useEffect(() => seek(0), [run, seek])
  const commit = (src: string, q: string) => {
    setCommitted({ source: src, query: q })
    setPinned(null)
  }
  const pickPreset = (name: PresetName) => {
    const q = PRESETS[name].queries[0] ?? ''
    setPreset(name)
    setSource(PRESETS[name].program)
    setQueryText(q)
    commit(PRESETS[name].program, q)
  }
  const stale = committed.source !== source || committed.query !== queryText

  const last = Math.max(0, steps.length - 1)
  const t = Math.min(playback.frame, last)
  const step = steps[t]
  const nodes = useMemo(() => (run.ok ? run.nodes : []), [run])
  const created = nodes.filter((n) => n.created <= t)
  // The node being worked on: the one made (or closed) most recently.
  const current = created.length > 0 ? (created[created.length - 1]?.id ?? null) : null
  const focus = pinned !== null && (nodes[pinned]?.created ?? Infinity) <= t ? pinned : current

  // The whole tree laid out once (tidy tree), so nodes keep their places as they appear.
  const compact = nodes.length > LABELLED_NODES
  const finalLabels = useMemo(
    () =>
      nodes.map((n) =>
        n.kind === 'success'
          ? '□'
          : n.kind === 'failure'
            ? clip(`✗ ${n.goals}`, 30)
            : n.kind === 'error'
              ? '!'
              : clip(n.goals === '[]' ? '□' : n.goals, 34),
      ),
    [nodes],
  )
  const layout = useMemo(() => {
    if (nodes.length === 0) return null
    const width = (i: number) => (compact ? 10 : Math.max(24, 7 * (finalLabels[i]?.length ?? 1) + 16))
    return tidyTree(
      {
        nodes: nodes.map((n, i) => ({ id: `n${n.id}`, width: width(i), height: compact ? 10 : 26 })),
        edges: nodes.flatMap((n) => (n.parent === null ? [] : [{ from: `n${n.parent}`, to: `n${n.id}` }])),
      },
      { levelSep: compact ? 24 : 34, siblingSep: compact ? 6 : 12, margin: 0 },
    )
  }, [nodes, compact, finalLabels])
  const tree = useMemo(() => {
    if (layout === null) return null
    const hasChildren = new Set(created.flatMap((n) => (n.parent === null ? [] : [n.parent])))
    const shown: StructureNode[] = created.map((n) => {
      const status = statusAt(n, t, hasChildren.has(n.id))
      const slot = STATUS_SLOT[status]
      const box = layout.nodes[`n${n.id}`]
      const label = compact
        ? ''
        : status === 'success'
          ? clip(`□ ${run.ok ? (run.answers[nodesBefore(nodes, n)]?.text ?? 'proved') : 'proved'}`, 30)
          : status === 'failure'
            ? clip(`✗ ${n.goals}`, 30)
            : status === 'error'
              ? '!'
              : clip(n.goals === '[]' ? '□' : n.goals, 34)
      return {
        id: `n${n.id}`,
        label,
        role: 'other',
        detail: `${n.via}: ${n.goals}`,
        ...(box === undefined ? {} : { position: [box.x, box.y] as const }),
        look: {
          shape: compact ? 'circle' : label.length > 2 ? 'round' : 'circle',
          fill: slot ?? 'bg',
          fillOpacity: slot === null ? 1 : 0.3,
          stroke: n.id === pinned ? 'accent' : (slot ?? 'fg'),
          strokeWidth: n.id === current ? 3 : n.id === pinned ? 2.5 : 1.2,
        },
      }
    })
    const edges: StructureEdge[] = created.flatMap((n) => {
      if (n.parent === null) return []
      const m = /#(\d+)$/.exec(n.via)
      return [
        {
          from: `n${n.parent}`,
          to: `n${n.id}`,
          directed: true,
          ...(compact || !m ? {} : { label: m[1] ?? '' }),
          look: { stroke: 'muted', strokeWidth: 1 },
        },
      ]
    })
    return structure('tree', shown, edges, { direction: 'down' })
  }, [layout, created, t, compact, run, nodes, pinned, current])

  const answersSoFar = run.ok && step ? run.answers.slice(0, step.answers) : []
  const allAnswers = run.ok ? run.answers.length : 0
  const preset0 = PRESETS[preset]
  const focusNode = focus === null ? undefined : nodes[focus]
  const focusStatus =
    focusNode === undefined
      ? null
      : statusAt(
          focusNode,
          t,
          created.some((m) => m.parent === focusNode.id),
        )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Prolog: logic as a program"
      purpose="A Prolog program is facts and rules; a query asks whether something follows from them. Prolog answers by resolution: it replaces the leftmost goal by the body of a clause whose head unifies with it, and when it runs out of clauses it backtracks to the last choice point. Every step is one node of the search tree."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={2}>
            <Select label="program" value={preset} onChange={pickPreset} options={PRESET_OPTIONS} />
            <NumberField
              label="steps drawn (large trees draw slowly)"
              value={values.drawn}
              onChange={(v) => set({ drawn: v })}
              min={100}
              max={50_000}
              integer
              ladder={[1200, 5000, 20_000, 40_000]}
            />
          </ControlPanel>
          <div className="w-full">
            <Player controller={playback} stamp={(p) => `${p} of ${last}`} />
          </div>
        </div>
      }
      readouts={
        step
          ? [
              { label: 'step', value: String(t) },
              { label: 'nodes', value: String(step.nodes) },
              { label: 'choice points', value: String(step.choicepoints) },
              { label: 'depth', value: String(step.depth) },
              { label: 'solutions', value: String(step.answers) },
              { label: 'inferences', value: String(step.inferences) },
            ]
          : []
      }
      exportFormats={[]}
      caption={
        <>
          Edit the program or the query and press Run (or ⌘↵ in the editor, Enter in the query box); the chips are
          queries to try. Step 0 is the query. Play or step: each step calls the leftmost goal with the next clause
          whose head unifies with it (the edge label is the clause number; a node shows the goals left), runs a built-in
          such as is, \=, ! or \+, or closes a branch. Green □ nodes are proofs (a solution), red ✗ nodes are failures,
          and the heavy-ringed node is the one made most recently. Unification makes two terms equal by binding
          variables (X = tom); a clause&apos;s variables are renamed first (_2), so each use is fresh. Backtracking is
          depth first: after a success or failure Prolog returns to the most recent node with clauses left, which is why
          the tree grows left to right. Hover a node to see how it was reached; click to pin it (click again to unpin).
          Large trees draw dots without labels.
        </>
      }
    >
      <div className="grid gap-3 text-left md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <label className="flex flex-col gap-1 text-xs">
          <span className="text-muted-foreground">Prolog program</span>
          <textarea
            aria-label="Prolog program"
            className="min-h-56 rounded-md border border-border bg-background p-2 font-mono text-xs"
            spellCheck={false}
            value={source}
            onChange={(e) => setSource(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
                e.preventDefault()
                commit(source, queryText)
              }
            }}
          />
        </label>
        <div className="flex flex-col gap-2">
          <label className="flex flex-col gap-1 text-xs">
            <span className="text-muted-foreground">query (?-)</span>
            <input
              aria-label="query"
              className="h-8 rounded-md border border-border bg-background px-2 font-mono text-sm"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') commit(source, queryText)
              }}
            />
          </label>
          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              className={`${BUTTON} ${stale ? 'bg-primary text-primary-foreground hover:bg-primary/90' : ''}`}
              onClick={() => commit(source, queryText)}
            >
              Run query (⌘↵)
            </button>
            {preset0.queries.map((q) => (
              <button
                type="button"
                key={q}
                aria-label={`query ${q}`}
                className={`${BUTTON} h-7 font-mono text-xs ${committed.query === q && committed.source === source ? 'bg-muted' : ''}`}
                onClick={() => {
                  setQueryText(q)
                  commit(source, q)
                }}
              >
                ?- {q}
              </button>
            ))}
          </div>
          {run.ok ? (
            <span className={`text-xs ${step?.status === 'error' ? 'text-destructive' : ''}`}>
              {run.message}
              {stale ? ' The program or query has changed: run it again.' : ''}
            </span>
          ) : (
            <span className="text-xs text-destructive">{run.message}</span>
          )}
          {run.ok && run.full && run.full.answers.length > 0 && (
            <div className="text-xs">
              <div className="mb-1 text-muted-foreground">
                solutions of the whole search (run without drawing; {run.full.answers.length})
              </div>
              <ol className="flex flex-col gap-1 font-mono">
                {run.full.answers.slice(0, 20).map((s, i) => (
                  <li key={i}>
                    {i + 1}. <SolutionView answer={s} />
                  </li>
                ))}
              </ol>
            </div>
          )}
          <div className="text-xs">
            <div className="mb-1 text-muted-foreground">
              solutions found by step {t} ({answersSoFar.length} of {allAnswers})
            </div>
            {answersSoFar.length === 0 ? (
              <div className="text-muted-foreground">none yet</div>
            ) : (
              <ol className="flex flex-col gap-0.5 font-mono">
                {answersSoFar.map((s, i) => (
                  <li key={i}>
                    {i + 1}. <SolutionView answer={s} />
                  </li>
                ))}
              </ol>
            )}
          </div>
        </div>
      </div>
      <div className="mt-3 min-h-12 font-prose text-[15px] leading-snug">
        {run.ok && step ? explain(step, run.db, run.answers, committed.query) : 'Fix the program to run the query.'}
      </div>
      <div className="mt-2 w-full">
        {tree && run.ok ? (
          <div role="img" aria-label="SLD search tree" className="w-full">
            <StructureView
              structure={tree}
              layout="manual"
              frame={false}
              zoomControls={false}
              onNodeClick={(node) => {
                const id = Number(node.id.slice(1))
                setPinned((p) => (p === id ? null : id))
              }}
            />
          </div>
        ) : (
          <span className="text-xs text-destructive">No tree: the program or query did not parse.</span>
        )}
      </div>
      <div className="mt-2">
        {run.ok && focusNode !== undefined && focusStatus !== null ? (
          <NodeDetails node={focusNode} status={focusStatus} db={run.db} />
        ) : (
          <span className="text-xs text-muted-foreground">Click a node to see how it was reached.</span>
        )}
      </div>
    </FigureFrame>
  )
}

/** The index of a success node's answer: how many success nodes were made before it. */
function nodesBefore(nodes: readonly TreeNode[], n: TreeNode): number {
  let k = 0
  for (const m of nodes) {
    if (m.id === n.id) return k
    if (m.kind === 'success') k++
  }
  return k
}
