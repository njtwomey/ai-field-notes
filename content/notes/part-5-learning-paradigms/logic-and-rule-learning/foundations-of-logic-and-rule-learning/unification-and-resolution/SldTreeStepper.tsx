import { useEffect, useMemo, useState } from 'react'
import { tidyTree } from 'omai-render/layout'
import { FigureFrame, Player, Select, usePlayback, useParams } from 'omai-render/react'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramEdge, DiagramNode, DiagramSpec, Tone } from '@/components/diagram/types'
import { showBindings, showClause, showTerm } from '../../_shared/prolog-text'
import {
  formatSolution,
  sldProgram,
  sldTrace,
  sldTree,
  type SldEvent,
  type SldNode,
  type SldNodeStatus,
  type SldProgram,
  type SldState,
} from '../_shared/sld-trace'

const SOURCE = `parent(ann, bob).
parent(bob, cid).
parent(bob, dee).
parent(cid, eve).
grandparent(X, Z) :- parent(X, Y), parent(Y, Z).
ancestor(X, Y) :- parent(X, Y).
ancestor(X, Z) :- parent(X, Y), ancestor(Y, Z).`

const QUERIES = ['grandparent(ann, W)', 'ancestor(ann, eve)', 'ancestor(X, eve)', 'grandparent(cid, W)'] as const
type Query = (typeof QUERIES)[number]

const STATUS_TONE: Record<SldNodeStatus, Tone> = {
  open: 'ink',
  expanded: 'ink',
  success: 2,
  failure: 1,
  limit: 'neutral',
  error: 1,
}

const show = showTerm
const clip = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1)}…` : s)

/** A node's status as of step t (the tree's statuses are those at the last step). */
function statusAt(n: SldNode, t: number, hasChildren: boolean): SldNodeStatus {
  if (n.closed !== null && n.closed <= t) return n.status
  return hasChildren ? 'expanded' : 'open'
}

/** One step in words. */
function explain(e: SldEvent, s: SldState, clauses: SldProgram['clauses']): string {
  switch (e.kind) {
    case 'start':
      return `Step 0: the query is the first resolvent: ${s.goals!.map(show).join(', ')}. SLD resolution always selects the leftmost goal.`
    case 'resolve':
      return `Step ${s.t}: ${e.retry ? 'backtrack and ' : ''}resolve ${show(e.goal)} with clause ${e.clause + 1}, ${showClause(clauses[e.clause])} Its variables are renamed apart, the head ${show(e.head)} unifies with the goal by ${e.unifier.length ? showBindings(e.unifier) : 'the empty substitution'}, and the body replaces the goal.${e.alternatives > 0 ? ` ${e.alternatives} more clause${e.alternatives > 1 ? 's' : ''} wait${e.alternatives > 1 ? '' : 's'} at this choice point.` : ''}`
    case 'success':
      return `Step ${s.t}: the resolvent is empty, so the query is proved with ${formatSolution(s.solutions[e.solution])}. The search backtracks for more answers.`
    case 'fail':
      return `Step ${s.t}: failure: ${e.reason}. The search backtracks to the most recent choice point.`
    case 'error':
      return `Step ${s.t}: error: ${e.message}.`
    case 'exhausted':
      return `Step ${s.t}: no choice point is left. The search is complete with ${s.solutions.length} answer${s.solutions.length === 1 ? '' : 's'}.`
  }
}

// The program is read once, and each query's trace and tree are computed on first use and kept: at most 400 steps,
// branches deeper than 30 steps cut off (every query here finishes in under 50 steps).
const PROGRAM = sldProgram(SOURCE)
/** Pixels per grid unit of the diagram; the tree is laid out in pixels. */
const UNIT = 40
/** A node's width in pixels: room for the longest label it can show (goals, a proof or a failure mark). */
function widthOf(n: SldNode): number {
  const goals = n.goals.length ? n.goals.slice(0, 2).map(show).join(', ') + (n.goals.length > 2 ? ', …' : '') : '□'
  const chars = n.goals.length === 0 ? 28 : Math.min(40, goals.length + 2)
  return Math.max(28, chars * 6.5 + 16)
}
type Run = { states: SldState[]; nodes: SldNode[]; place: Record<string, { x: number; y: number }> }
const RUNS = new Map<string, Run>()
function runOf(query: string): Run {
  const cached = RUNS.get(query)
  if (cached) return cached
  const states = sldTrace(PROGRAM, query, { maxDepth: 30, maxStates: 400 })
  const nodes = sldTree(states)
  // The whole tree is laid out once, each node sized for its longest label, so nodes keep their places as the search
  // grows (about 6.5 pixels per character of the small label type).
  const layout = tidyTree(
    {
      nodes: nodes.map((n) => ({ id: String(n.id), width: widthOf(n), height: 28 })),
      edges: nodes.flatMap((n) => (n.parent === null ? [] : [{ from: String(n.parent), to: String(n.id) }])),
    },
    { levelSep: 34, siblingSep: 12, margin: 0 },
  )
  const place = Object.fromEntries(
    Object.entries(layout.nodes).map(([id, b]) => [id, { x: b.x / UNIT, y: b.y / UNIT }]),
  )
  const r = { states, nodes, place }
  RUNS.set(query, r)
  return r
}

/** The SLD tree of a query against the family program, grown one resolution step at a time. */
export function SldTreeStepper() {
  const { values, set } = useParams({ query: 'grandparent(ann, W)' as Query })
  const program = PROGRAM
  const run = runOf(values.query)
  const last = run.states.length - 1
  const playback = usePlayback(run.states.length, { fps: 60 })
  const { pause, seek } = playback
  const [picked, setPicked] = useState<number | null>(null)
  useEffect(() => {
    pause()
    seek(0)
    setPicked(null)
  }, [values.query, pause, seek])
  const t = Math.min(playback.frame, last)
  const s = run.states[t]

  const view = useMemo(() => {
    const created = new Set(run.nodes.filter((n) => n.created <= t).map((n) => n.id))
    const parents = new Set(run.nodes.filter((n) => n.created <= t && n.parent !== null).map((n) => n.parent!))
    const status = run.nodes.map((n) => statusAt(n, t, parents.has(n.id)))
    const labels = run.nodes.map((n, i) => {
      if (status[i] === 'success') {
        const sol = n.solution === null ? null : run.states[last].solutions[n.solution]
        return clip(`□ ${sol ? formatSolution(sol) : ''}`, 28)
      }
      const goals = n.goals.length ? n.goals.slice(0, 2).map(show).join(', ') + (n.goals.length > 2 ? ', …' : '') : '□'
      return status[i] === 'failure' ? clip(`✗ ${goals}`, 34) : clip(goals, 40)
    })
    return { created, status, labels }
  }, [run, t, last])

  const current = s.event.kind !== 'exhausted' ? (s.goals === null && 'node' in s.event ? s.event.node : s.node) : null
  const focus = picked !== null && view.created.has(picked) ? run.nodes[picked] : null

  const spec: DiagramSpec = useMemo(() => {
    const shown = run.nodes.filter((n) => view.created.has(n.id))
    const nodes: DiagramNode[] = shown.map((n) => ({
      id: String(n.id),
      ...run.place[String(n.id)],
      shape: view.labels[n.id].length > 2 ? ('box' as const) : ('circle' as const),
      w: view.labels[n.id].length > 2 ? widthOf(n) / UNIT : 0.7,
      h: 0.7,
      label: view.labels[n.id],
      small: true,
      tone: STATUS_TONE[view.status[n.id]],
      state: n.id === current ? ('active' as const) : undefined,
    }))
    const edges: DiagramEdge[] = shown.flatMap((n) =>
      n.parent === null
        ? []
        : [
            {
              from: `${n.parent}:s`,
              to: `${n.id}:n`,
              route: 'straight' as const,
              arrow: 'end' as const,
              label: n.clause !== null ? String(n.clause + 1) : undefined,
            },
          ],
    )
    return { unit: UNIT, nodes, edges }
  }, [run, view, current])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="SLD resolution of a query"
      playback={playback}
      controls={
        <>
          <Select
            label="query"
            value={values.query}
            options={QUERIES.map((q) => ({ value: q, label: q }))}
            onChange={(v) => set({ query: v })}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(k) => `step ${Math.min(k, last)} of ${last}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'nodes', value: view.created.size },
        { label: 'choice points', value: s.choices.length },
        { label: 'answers so far', value: s.solutions.map(formatSolution).join('; ') || 'none' },
        ...(focus
          ? [
              {
                label: `node ${focus.id}`,
                value: `${focus.goal ? `resolved ${show(focus.goal)}` : 'the query'}${focus.clause !== null ? ` with clause ${focus.clause + 1}` : ''}; unifier ${focus.unifier.length ? showBindings(focus.unifier) : '{}'}; goals left ${focus.goals.length ? focus.goals.map(show).join(', ') : '□'}`,
              },
            ]
          : []),
      ]}
      caption="Pick a query and step through its proof search. Step 0 is the query. Each step resolves the leftmost goal with the next clause whose head unifies with it (the edge label is the clause number, and each node shows the first two goals left), or closes a branch. A node with no goals left (□) is a proof and gives an answer; a node whose leftmost goal unifies with no clause head (✗) fails, and the search backtracks to the most recent node with clauses left. Hover a node to read its goal, clause and unifier."
    >
      <div className="mb-3 grid gap-3 text-left text-sm md:grid-cols-[minmax(0,0.8fr)_minmax(0,1fr)]">
        <pre className="font-mono text-xs leading-relaxed">
          {SOURCE.split('\n')
            .map((l, i) => `${i + 1}  ${l}`)
            .join('\n')}
        </pre>
        <div className="font-prose text-[15px] leading-snug">{explain(s.event, s, program.clauses)}</div>
      </div>
      <Diagram
        spec={spec}
        ariaLabel="SLD tree of the query"
        onNodeHover={(id) => setPicked(id === null ? null : Number(id))}
      />
    </FigureFrame>
  )
}
