import {
  bfsAlgorithm,
  dfsAlgorithm,
  digraph,
  graph,
  rootTree,
  tarjanAlgorithm,
  topologicalSortAlgorithm,
  type ComponentSearchState,
  type DfsEdgeKind,
  type DfsState,
  type Graph,
  type TopologicalState,
} from 'omai-engine/graph'
import { structure, type StructureEdge, type StructureNode } from 'omai-engine/scene'
import { useEffect, useMemo, useState } from 'react'
import { FigureFrame, Player, StructureView, usePlayback } from 'omai-render/react'
import { Columns, Framed, GraphPanel, Sequence, slotPaint, type ItemState } from '../_shared/common'
import { colourState, edgeIndex, frames, lettered, placed, stateAt } from '../_shared/data'

// ── Breadth-first against depth-first ───────────────────────────────────────────────────────────────────────────────

/** A directed graph whose depth-first search from a meets all four edge classes. */
const SEARCH = lettered('abcdefgh', ['ab', 'ac', 'af', 'bd', 'be', 'cf', 'da', 'ed', 'fg', 'gc', 'hg', 'he'])
const SEARCH_AT = placed('abcdefgh', {
  a: [0, 1.5],
  b: [2, 0],
  c: [2, 3],
  d: [4, -0.5],
  e: [4, 1.5],
  f: [4, 3.5],
  g: [6, 2.5],
  h: [6, 0.5],
})
const SEARCH_EDGE = edgeIndex(SEARCH)

const CLASS_TONE: Record<DfsEdgeKind, number> = { tree: 0, back: 1, forward: 2, cross: 3 }
const CLASS_LETTER: Record<DfsEdgeKind, string> = { tree: 'T', back: 'B', forward: 'F', cross: 'C' }

const name = (g: Graph, v: number) => g.labels[v] ?? ''
const letters = (g: Graph, xs: readonly number[]) => xs.map((v) => name(g, v))

/** A breadth-first frame: one layer per step (omai-engine's bfsAlgorithm). */
type BfsFrame = { distance: number[]; parent: number[]; frontier: number[] }
const keepBfs = (s: { distance: Int32Array; parent: Int32Array; frontier: readonly number[] }): BfsFrame => ({
  distance: Array.from(s.distance),
  parent: Array.from(s.parent),
  frontier: [...s.frontier],
})

/** A depth-first frame: colours, times, the stack and the classified edges (edge index → class). */
type DfsFrame = {
  colour: number[]
  discovery: number[]
  finish: number[]
  parent: number[]
  stack: number[]
  edgeClass: Map<number, DfsEdgeKind>
  event: DfsState['event']
}
const keepDfs =
  (g: Graph) =>
  (s: DfsState): DfsFrame => {
    const at = edgeIndex(g)
    return {
      colour: Array.from(s.colour),
      discovery: Array.from(s.discovery),
      finish: Array.from(s.finish),
      parent: Array.from(s.parent),
      stack: s.stack.map(([v]) => v),
      edgeClass: new Map(s.edges.map((e) => [at(e.source, e.target), e.kind])),
      event: s.event,
    }
  }

function describeBfs(s: BfsFrame, t: number): string {
  if (t === 0) return `start at ${letters(SEARCH, s.frontier).join(', ')}`
  if (s.frontier.length === 0) return 'done: the last layer had no new neighbours'
  return `layer ${t}: discover ${letters(SEARCH, s.frontier).join(', ')}`
}

function describeDfs(s: DfsFrame): string {
  const e = s.event
  if (e === undefined) return 'start'
  if (e.kind === 'discover') return `new root ${name(SEARCH, e.source)}`
  if (e.kind === 'finish') return `finish ${name(SEARCH, e.source)}`
  return `${name(SEARCH, e.source)}→${name(SEARCH, e.target)}: ${e.kind}`
}

const bfsNodeState = (s: BfsFrame, v: number): ItemState =>
  (s.distance[v] ?? -1) < 0 ? 'idle' : s.frontier.includes(v) ? 'active' : 'done'
const bfsTreeEdges = (s: BfsFrame) =>
  new Set(s.parent.flatMap((u, v) => (u >= 0 ? [SEARCH_EDGE(u, v)] : [])).filter((k) => k >= 0))

export function SearchSpecimen() {
  const bfs = useMemo(() => frames(bfsAlgorithm(SEARCH, 0), 50, keepBfs), [])
  const dfs = useMemo(() => frames(dfsAlgorithm(SEARCH), 500, keepDfs(SEARCH)), [])
  const count = Math.max(bfs.length, dfs.length)
  const playback = usePlayback(count, { fps: 2 })
  const step = Math.min(playback.frame, count - 1)
  const b = stateAt(bfs, step)
  const d = stateAt(dfs, step)
  const bfsTree = bfsTreeEdges(b)
  // The edges that discovered the newest layer.
  const newest = new Set(b.frontier.map((v) => SEARCH_EDGE(b.parent[v] ?? -1, v)).filter((k) => k >= 0))
  const dfsEdge =
    d.event !== undefined && d.event.kind !== 'discover' && d.event.kind !== 'finish'
      ? SEARCH_EDGE(d.event.source, d.event.target)
      : -1
  const dfsCurrent = d.stack[d.stack.length - 1] ?? d.event?.source ?? -1

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Breadth-first against depth-first search"
      purpose="The same search with a queue goes wide, level by level; with a stack it goes deep and classifies every edge as tree, back, forward or cross."
      controls={
        <div className="w-full">
          <Player controller={playback} stamp={(f) => `step ${f} of ${count - 1}`} />
        </div>
      }
      readouts={[
        { label: 'breadth-first', value: describeBfs(b, Math.min(step, bfs.length - 1)) },
        { label: 'depth-first', value: describeDfs(d) },
      ]}
      playback={playback}
      exportFormats={[]}
      caption="omai-engine's bfsAlgorithm expands one whole layer per step from a (h is never reached from a), noting each node's depth; its tree edges are in slot 0 and the edges that found the newest layer are drawn heavier. omai-engine's dfsAlgorithm takes one event per step (discover a root, examine one edge, or finish a node) over the whole graph, noting discovery/finish times and colouring each examined edge by its class: T tree, B back, F forward, C cross. Nodes are idle until discovered, active in the frontier or on the stack, done afterwards; the node on top of the stack is highlighted."
    >
      <Columns
        panels={[
          {
            title: 'breadth-first: a FIFO queue, one layer per step',
            body: (
              <GraphPanel
                graph={SEARCH}
                positions={SEARCH_AT}
                ariaLabel="Breadth-first search"
                nodeState={(v) => bfsNodeState(b, v)}
                nodeNote={(v) => ((b.distance[v] ?? -1) >= 0 ? `$${b.distance[v]}$` : undefined)}
                edgeState={(k) => (newest.has(k) ? 'active' : bfsTree.has(k) ? 'done' : 'idle')}
                edgeTone={(k) => (bfsTree.has(k) ? 0 : undefined)}
              />
            ),
            footer: <Sequence label="frontier" ends="front first" items={letters(SEARCH, b.frontier)} />,
          },
          {
            title: 'depth-first: a LIFO stack',
            body: (
              <GraphPanel
                graph={SEARCH}
                positions={SEARCH_AT}
                ariaLabel="Depth-first search"
                nodeState={(v) => colourState(d.colour[v] ?? 0)}
                nodeHighlight={(v) => v === dfsCurrent}
                nodeNote={(v) => {
                  const t0 = d.discovery[v] ?? -1
                  const t1 = d.finish[v] ?? -1
                  return t0 >= 0 ? `$${t0}/${t1 >= 0 ? t1 : '\\cdot'}$` : undefined
                }}
                edgeState={(k) => (k === dfsEdge ? 'active' : d.edgeClass.has(k) ? 'done' : 'idle')}
                edgeTone={(k) => {
                  const c = d.edgeClass.get(k)
                  return c === undefined ? undefined : CLASS_TONE[c]
                }}
                edgeLabel={(k) => {
                  const c = d.edgeClass.get(k)
                  return c === undefined ? undefined : CLASS_LETTER[c]
                }}
              />
            ),
            footer: <Sequence label="stack" ends="bottom first" items={letters(SEARCH, d.stack)} />,
          },
        ]}
      />
    </FigureFrame>
  )
}

/** A search tree as a tree structure: the reached nodes under their parents, unrevealed ones invisible. */
function searchTree(
  parent: readonly number[],
  reached: (v: number) => boolean,
  shown: (v: number) => ItemState | 'hidden',
  note: (v: number) => string,
  activeEdge: (v: number) => boolean,
) {
  const nodes: StructureNode[] = []
  const edges: StructureEdge[] = []
  parent.forEach((u, v) => {
    if (!reached(v)) return
    const state = shown(v)
    const hidden = state === 'hidden'
    nodes.push({
      id: `n${v}`,
      label: hidden ? '' : name(SEARCH, v),
      role: 'other',
      ...(hidden ? {} : { note: { text: note(v), position: 'right' as const } }),
      look: {
        shape: 'circle',
        fill: 'bg',
        stroke: state === 'active' ? 'accent' : 'fg',
        strokeWidth: state === 'active' ? 2.5 : 1.2,
        ...(hidden ? { opacity: 0 } : {}),
      },
    })
    if (u >= 0)
      edges.push({
        from: `n${u}`,
        to: `n${v}`,
        directed: true,
        look: {
          stroke: activeEdge(v) ? 'accent' : slotPaint(0),
          strokeWidth: activeEdge(v) ? 3 : 1.5,
          ...(hidden ? { opacity: 0 } : {}),
        },
      })
  })
  return structure('tree', nodes, edges, { direction: 'down' })
}

/** The height of a search tree given by parents (rooted at a). */
const treeHeight = (parent: readonly number[]) => {
  const edges = parent.flatMap((u, v): [number, number][] => (u >= 0 ? [[u, v]] : []))
  return Math.max(0, ...Array.from(rootTree(graph(edges, { nodes: parent.length }), 0).depth))
}

/** The two searches' trees side by side: breadth-first is shallow and wide, depth-first deep and narrow. */
export function SearchTreesSpecimen() {
  const bfs = useMemo(() => frames(bfsAlgorithm(SEARCH, 0), 50, keepBfs), [])
  const dfs = useMemo(() => frames(dfsAlgorithm(SEARCH, 0), 500, keepDfs(SEARCH)), [])
  const count = Math.max(bfs.length, dfs.length)
  // The final trees from a: their layout stays put while the player reveals nodes as they are discovered.
  const bFinal = stateAt(bfs, bfs.length - 1)
  const dFinal = stateAt(dfs, dfs.length - 1)
  // The finished trees are the point (their shapes, shallow against deep), so the player opens at the end.
  const playback = usePlayback(count, { fps: 2 })
  const { seek } = playback
  const [opened, setOpened] = useState(false)
  useEffect(() => {
    if (opened) return
    seek(count - 1)
    setOpened(true)
  }, [opened, seek, count])
  const step = Math.min(playback.frame, count - 1)
  const b = stateAt(bfs, step)
  const d = stateAt(dfs, step)
  const dEdge = d.event !== undefined && d.event.kind === 'tree' ? d.event.target : -1
  const bTree = useMemo(
    () =>
      searchTree(
        bFinal.parent,
        (v) => (bFinal.distance[v] ?? -1) >= 0,
        (v) => ((b.distance[v] ?? -1) < 0 ? 'hidden' : b.frontier.includes(v) ? 'active' : 'done'),
        (v) => `$${b.distance[v]}$`,
        (v) => b.frontier.includes(v) && b.parent[v] !== -1,
      ),
    [bFinal, b],
  )
  const dTree = useMemo(
    () =>
      searchTree(
        dFinal.parent,
        (v) => (dFinal.discovery[v] ?? -1) >= 0,
        (v) => ((d.colour[v] ?? 0) === 0 ? 'hidden' : colourState(d.colour[v] ?? 0)),
        (v) => {
          const f = d.finish[v] ?? -1
          return `$${d.discovery[v]}/${f >= 0 ? f : '\\cdot'}$`
        },
        (v) => v === dEdge,
      ),
    [dFinal, d, dEdge],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The breadth-first and depth-first trees"
      purpose="Breadth-first reaches each node by a fewest-edge path, so its tree is as shallow as possible; depth-first follows one path as far as it goes, so its tree is deep."
      controls={
        <div className="w-full">
          <Player controller={playback} stamp={(f) => `step ${f} of ${count - 1}`} />
        </div>
      }
      readouts={[
        { label: 'breadth-first height', value: treeHeight(bFinal.parent) },
        { label: 'depth-first height', value: treeHeight(dFinal.parent) },
      ]}
      playback={playback}
      exportFormats={[]}
      caption="Searches from a, stepped as in the figure above (it opens on the finished trees; play to grow them): nodes appear when discovered, active while in the frontier or on the stack, done when finished; the edge that just discovered a node is highlighted. Breadth-first nodes note their depth, depth-first nodes discovery/finish times. Node h is not reachable from a, so neither tree holds it."
    >
      <Columns
        panels={[
          {
            title: 'breadth-first tree',
            body: <StructureView structure={bTree} layout="tree" frame={false} details={false} zoomControls={false} />,
          },
          {
            title: 'depth-first tree',
            body: <StructureView structure={dTree} layout="tree" frame={false} details={false} zoomControls={false} />,
          },
        ]}
      />
    </FigureFrame>
  )
}

// ── Kahn's topological sort ─────────────────────────────────────────────────────────────────────────────────────────

/** CLRS Figure 22.7: getting dressed. */
const CLOTHES = ['undershorts', 'pants', 'belt', 'shirt', 'tie', 'jacket', 'socks', 'shoes', 'watch']
const DRESSING = digraph(
  [
    ['undershorts', 'pants'],
    ['undershorts', 'shoes'],
    ['pants', 'belt'],
    ['pants', 'shoes'],
    ['belt', 'jacket'],
    ['shirt', 'belt'],
    ['shirt', 'tie'],
    ['tie', 'jacket'],
    ['socks', 'shoes'],
  ],
  { nodes: CLOTHES },
)

/** A frame of Kahn's algorithm: in-degrees over unplaced nodes, the order so far and the ready queue. */
type KahnFrame = { indegree: number[]; order: number[]; ready: number[] }
const keepKahn = (s: TopologicalState): KahnFrame => {
  const ready: [number, number][] = []
  for (let v = 0; v < DRESSING.n; v++) if (s.ready.has(v)) ready.push([v, s.ready.priority(v) ?? 0])
  ready.sort((a, b) => a[1] - b[1] || a[0] - b[0])
  return { indegree: Array.from(s.indegree), order: [...s.order], ready: ready.map((r) => r[0]) }
}

export function KahnSpecimen() {
  const run = useMemo(() => frames(topologicalSortAlgorithm(DRESSING, { rule: 'fifo' }), 100, keepKahn), [])
  const playback = usePlayback(run.length, { fps: 1 })
  const step = Math.min(playback.frame, run.length - 1)
  const s = stateAt(run, step)
  const prev = step > 0 ? stateAt(run, step - 1) : undefined
  const current = prev !== undefined && s.order.length > prev.order.length ? (s.order[s.order.length - 1] ?? -1) : -1
  const released = prev === undefined ? [] : s.ready.filter((v) => !prev.ready.includes(v))
  const output = new Set(s.order)
  const queued = new Set(s.ready)
  const decremented = (k: number) => DRESSING.edges[k]?.source === current
  const nodeState = (v: number): ItemState => (output.has(v) ? 'done' : queued.has(v) ? 'active' : 'idle')
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Kahn's algorithm: getting dressed"
      purpose="Repeatedly output a node with no remaining incoming edges: the order that comes out puts every edge forward."
      controls={
        <div className="w-full">
          <Player controller={playback} stamp={(f) => `step ${f} of ${run.length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'output', value: current >= 0 ? (CLOTHES[current] ?? '') : '—' },
        { label: 'released', value: released.map((v) => CLOTHES[v]).join(', ') || '—' },
      ]}
      playback={playback}
      exportFormats={[]}
      caption="omai-engine's topologicalSortAlgorithm with the 'fifo' rule. Each node carries its in-degree counting only edges from nodes not yet output. The queue holds the nodes at 0 (active). Each step outputs the front of the queue (done, highlighted) and decrements its out-neighbours along the heavier edges; those reaching 0 join the queue. The order below is a topological order: every edge points forward in it."
    >
      <Framed
        footer={
          <div className="flex flex-col gap-1">
            <Sequence label="queue" ends="front first" items={s.ready.map((v) => CLOTHES[v] ?? '')} />
            <Sequence label="order" items={s.order.map((v) => CLOTHES[v] ?? '')} />
          </div>
        }
      >
        <GraphPanel
          graph={DRESSING}
          shape="pill"
          ariaLabel="Clothing dependencies (CLRS Figure 22.7)"
          nodeState={nodeState}
          nodeHighlight={(v) => v === current}
          nodeNote={(v) => `$\\deg^- = ${s.indegree[v]}$`}
          notePosition="below"
          edgeState={(k) => (decremented(k) ? 'active' : output.has(DRESSING.edges[k]?.source ?? -1) ? 'done' : 'idle')}
        />
      </Framed>
    </FigureFrame>
  )
}

// ── Tarjan's strongly connected components ──────────────────────────────────────────────────────────────────────────

/** CLRS Figure 22.9. */
const SCC = lettered('abcdefgh', ['ab', 'bc', 'be', 'bf', 'cd', 'cg', 'dc', 'dh', 'ea', 'ef', 'fg', 'gf', 'gh', 'hh'])
const SCC_AT = placed('abcdefgh', {
  a: [0, 0],
  b: [2.5, 0],
  c: [5, 0],
  d: [7.5, 0],
  e: [0, 2.5],
  f: [2.5, 2.5],
  g: [5, 2.5],
  h: [7.5, 2.5],
})

/** A frame of Tarjan's algorithm, copied out of the engine's state. */
type TarjanFrame = {
  index: number[]
  low: number[]
  component: number[]
  stack: number[]
  path: number[]
  count: number
  node: number
}
const keepTarjan = (s: ComponentSearchState): TarjanFrame => ({
  index: Array.from(s.discovery),
  low: Array.from(s.low),
  component: Array.from(s.component),
  stack: [...s.stack],
  path: s.frames.map(([v]) => v),
  count: s.count,
  node: s.node,
})

function describeTarjan(s: TarjanFrame, prev: TarjanFrame | undefined): string {
  const nm = (v: number) => name(SCC, v)
  if (prev === undefined) return 'start'
  if (s.count > prev.count) {
    const members = s.component.flatMap((c, v) => (c === s.count - 1 ? [nm(v)] : []))
    return `finish ${nm(s.node)}: root of {${members.join(', ')}}`
  }
  if ((prev.index[s.node] ?? -1) < 0) return `visit ${nm(s.node)}`
  if (s.path.length < prev.path.length) return `finish ${nm(s.node)}: pass its low-link up`
  if ((s.low[s.node] ?? 0) < (prev.low[s.node] ?? 0)) return `${nm(s.node)}: an edge to the stack lowers its low-link`
  return `${nm(s.node)}: examine an edge`
}

export function TarjanSpecimen() {
  const run = useMemo(() => frames(tarjanAlgorithm(SCC), 500, keepTarjan), [])
  const playback = usePlayback(run.length, { fps: 2 })
  const step = Math.min(playback.frame, run.length - 1)
  const s = stateAt(run, step)
  const prev = step > 0 ? stateAt(run, step - 1) : undefined
  const comp = s.component
  const inComponent = (k: number) => {
    const e = SCC.edges[k]
    return e !== undefined && (comp[e.source] ?? -1) >= 0 && comp[e.source] === comp[e.target]
  }
  const nodeState = (v: number): ItemState =>
    (comp[v] ?? -1) >= 0 ? 'done' : (s.index[v] ?? -1) >= 0 ? 'active' : 'idle'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tarjan's strongly connected components"
      purpose="One depth-first search finds every strongly connected component: a node whose low-link equals its own index roots a component, popped off the stack."
      controls={
        <div className="w-full">
          <Player controller={playback} stamp={(f) => `step ${f} of ${run.length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: describeTarjan(s, prev) },
        { label: 'components', value: s.count },
      ]}
      playback={playback}
      exportFormats={[]}
      caption="omai-engine's tarjanAlgorithm. Each visited node shows index/low-link: its discovery index, and the least index reachable from its subtree through one edge to a node still on Tarjan's stack. Visited nodes are active until their component is complete. When a node finishes with low-link equal to its index it is the root of a component: the stack is popped down to it and the component takes a colour (numbered in the order completed, a reverse topological order)."
    >
      <Framed
        footer={
          <div className="flex flex-col gap-1">
            <Sequence label="Tarjan's stack" ends="bottom first" items={letters(SCC, s.stack)} />
            <Sequence label="search path" ends="root first" items={letters(SCC, s.path)} />
          </div>
        }
      >
        <GraphPanel
          graph={SCC}
          positions={SCC_AT}
          ariaLabel="CLRS Figure 22.9"
          nodeState={nodeState}
          nodeTone={(v) => ((comp[v] ?? -1) >= 0 ? (comp[v] ?? 0) % 8 : undefined)}
          nodeHighlight={(v) => v === s.node}
          nodeNote={(v) => ((s.index[v] ?? -1) >= 0 ? `$${s.index[v]}/${s.low[v]}$` : undefined)}
          edgeState={(k) => (inComponent(k) ? 'done' : 'idle')}
          edgeTone={(k) => (inComponent(k) ? (comp[SCC.edges[k]?.source ?? 0] ?? 0) % 8 : undefined)}
        />
      </Framed>
    </FigureFrame>
  )
}
