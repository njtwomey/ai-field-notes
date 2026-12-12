import { kruskalAlgorithm, primAlgorithm, type SpanningTreeState } from 'omai-engine/graph'
import { useMemo } from 'react'
import { FigureFrame, Player, usePlayback } from 'omai-render/react'
import { Columns, GraphPanel, Sequence, type ItemState } from '../_shared/common'
import { frames, lettered, placed, stateAt } from '../_shared/data'

// ── Kruskal against Prim ────────────────────────────────────────────────────────────────────────────────────────────

/** CLRS Figure 23.1: a connected weighted graph whose minimum spanning tree weighs 37. */
const MST = lettered(
  'abcdefghi',
  [
    ['ab', 4],
    ['ah', 8],
    ['bc', 8],
    ['bh', 11],
    ['cd', 7],
    ['cf', 4],
    ['ci', 2],
    ['de', 9],
    ['df', 14],
    ['ef', 10],
    ['fg', 2],
    ['gh', 1],
    ['gi', 6],
    ['hi', 7],
  ],
  false,
)
const MST_AT = placed('abcdefghi', {
  a: [0, 1.5],
  b: [2, 0],
  c: [4, 0],
  d: [6, 0],
  e: [8, 1.5],
  f: [6, 3],
  g: [4, 3],
  h: [2, 3],
  i: [3, 1.5],
})

const weightOf = (k: number) => MST.edges[k]?.weight ?? 0
const label = (v: number) => MST.labels[v] ?? ''
const edgeName = (k: number) => {
  const e = MST.edges[k]
  return e ? `${label(e.source)}${label(e.target)}` : ''
}
/** The edges lightest first, ties by index: the order Kruskal takes them in. */
const SORTED = MST.edges.map((_, k) => k).sort((p, q) => weightOf(p) - weightOf(q) || p - q)

/** A frame of a spanning-tree run, copied out of the engine's state (which changes in place). */
type MstFrame = {
  chosen: number[]
  edge: number
  accepted: boolean
  weight: number
  cursor: number
  inTree: number[]
  /** Prim: the frontier, each node with the edge it would join by, cheapest first. */
  queued: { node: number; edge: number }[]
}

const keep = (s: SpanningTreeState): MstFrame => {
  const queued: { node: number; edge: number; p: number }[] = []
  for (let v = 0; v < MST.n; v++)
    if (s.queue.has(v)) queued.push({ node: v, edge: s.via[v] ?? -1, p: s.queue.priority(v) ?? 0 })
  queued.sort((a, b) => a.p - b.p || a.node - b.node)
  return {
    chosen: [...s.chosen],
    edge: s.edge,
    accepted: s.accepted,
    weight: s.weight,
    cursor: s.cursor,
    inTree: Array.from(s.inTree),
    queued: queued.map(({ node, edge }) => ({ node, edge })),
  }
}

function describeKruskal(s: MstFrame, done: boolean): string {
  if (s.edge < 0) return 'start'
  const text = `${edgeName(s.edge)} (${weightOf(s.edge)}): ${s.accepted ? 'joins two trees' : 'closes a cycle'}`
  return done ? `${text}; done` : text
}

function describePrim(s: MstFrame, prev: MstFrame | undefined): string {
  const added = s.inTree.findIndex((x, v) => x === 1 && prev?.inTree[v] !== 1)
  if (prev === undefined) return 'start'
  if (added < 0) return 'done'
  if (s.edge < 0) return `start at ${label(added)}`
  return `${edgeName(s.edge)} (${weightOf(s.edge)}): adds ${label(added)}`
}

export function SpanningTreeSpecimen() {
  const kruskal = useMemo(() => frames(kruskalAlgorithm(MST), 200, keep), [])
  const prim = useMemo(() => frames(primAlgorithm(MST), 200, keep), [])
  const count = Math.max(kruskal.length, prim.length)
  const playback = usePlayback(count, { fps: 2 })
  const step = Math.min(playback.frame, count - 1)
  const k = stateAt(kruskal, step)
  const p = stateAt(prim, step)
  const pPrev = step > 0 ? stateAt(prim, step - 1) : undefined
  const pCurrent = p.inTree.findIndex((x, v) => x === 1 && pPrev !== undefined && pPrev.inTree[v] !== 1)

  const kTree = new Set(k.chosen)
  const kSeen = new Set(SORTED.slice(0, k.cursor))
  const kTouched = new Set(k.chosen.flatMap((e) => [MST.edges[e]?.source ?? -1, MST.edges[e]?.target ?? -1]))
  const kEdge = (e: number): ItemState => (e === k.edge ? 'active' : kTree.has(e) ? 'done' : 'idle')

  const pTree = new Set(p.chosen)
  const pQueued = new Set(p.queued.map((q) => q.edge).filter((e) => e >= 0))
  const pEdge = (e: number): ItemState =>
    e === p.edge ? 'active' : pTree.has(e) ? 'done' : pQueued.has(e) ? 'done' : 'idle'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Kruskal against Prim"
      purpose="Kruskal merges a forest by taking edges lightest first; Prim grows one tree by its lightest leaving edge. Both reach the same minimum weight."
      controls={
        <div className="w-full">
          <Player controller={playback} stamp={(f) => `step ${f} of ${count - 1}`} />
        </div>
      }
      readouts={[
        { label: 'Kruskal', value: `${describeKruskal(k, step >= kruskal.length - 1)}; weight ${k.weight}` },
        { label: 'Prim', value: `${describePrim(p, pPrev)}; weight ${p.weight}` },
      ]}
      playback={playback}
      exportFormats={[]}
      caption="CLRS Figure 23.1, by omai-engine's kruskalAlgorithm and primAlgorithm. Kruskal takes edges lightest first and keeps each that joins two trees of the forest (union–find decides); rejected edges are dashed. Prim grows one tree from a: each step adds the frontier node with the lightest joining edge (an indexed heap with decrease-key keeps one candidate edge per frontier node, in slot 2). Tree edges are in slot 0. Both end at weight 37."
    >
      <Columns
        panels={[
          {
            title: 'Kruskal: edges by weight, union–find',
            body: (
              <GraphPanel
                graph={MST}
                positions={MST_AT}
                showWeights
                ariaLabel="Kruskal's algorithm"
                nodeState={(v) => (kTouched.has(v) ? 'done' : 'idle')}
                edgeState={kEdge}
                edgeTone={(e) => (kTree.has(e) ? 0 : undefined)}
                edgeDashed={(e) => kSeen.has(e) && !kTree.has(e)}
              />
            ),
            footer: (
              <Sequence
                label="next"
                ends="lightest first"
                items={SORTED.slice(k.cursor, k.cursor + 6).map((e) => `${edgeName(e)} ${weightOf(e)}`)}
              />
            ),
          },
          {
            title: 'Prim: one tree, a heap of frontier nodes',
            body: (
              <GraphPanel
                graph={MST}
                positions={MST_AT}
                showWeights
                ariaLabel="Prim's algorithm"
                nodeState={(v) => (p.inTree[v] === 1 ? 'done' : 'idle')}
                nodeHighlight={(v) => v === pCurrent}
                edgeState={pEdge}
                edgeTone={(e) => (pTree.has(e) ? 0 : pQueued.has(e) ? 2 : undefined)}
              />
            ),
            footer: (
              <Sequence
                label="heap"
                ends="lightest first"
                items={p.queued
                  .slice(0, 6)
                  .map((q) => (q.edge >= 0 ? `${edgeName(q.edge)} ${weightOf(q.edge)}` : label(q.node)))}
              />
            ),
          },
        ]}
      />
    </FigureFrame>
  )
}
