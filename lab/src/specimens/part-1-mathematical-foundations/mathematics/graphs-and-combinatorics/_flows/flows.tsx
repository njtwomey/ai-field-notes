import { maxFlowAlgorithm, minCut, type MaxFlowState } from 'omai-engine/graph'
import { useMemo } from 'react'
import { FigureFrame, Player, usePlayback } from 'omai-render/react'
import { formatValue } from '@lab/views/format'
import { Framed, GraphPanel, Sequence } from '../_shared/common'
import { frames, lettered, placed, stateAt } from '../_shared/data'

// ── Edmonds–Karp ────────────────────────────────────────────────────────────────────────────────────────────────────

/** CLRS Figure 26.1: s, v₁ … v₄, t with capacities; the maximum flow is 23. */
const NET = lettered(
  'sabcdt',
  [
    ['sa', 16],
    ['sb', 13],
    ['ba', 4],
    ['ac', 12],
    ['cb', 9],
    ['bd', 14],
    ['dc', 7],
    ['ct', 20],
    ['dt', 4],
  ],
  true,
)
const NET_LABELS = ['s', 'v_1', 'v_2', 'v_3', 'v_4', 't'].map((x) => `$${x}$`)
const NET_AT = placed('sabcdt', { s: [0, 1.5], a: [2.5, 0], b: [2.5, 3], c: [5, 0], d: [5, 3], t: [7.5, 1.5] })
const capacity = (k: number) => NET.edges[k]?.weight ?? 0
/** The minimum cut once the flow is maximum: the nodes reachable from s in the final residual network. */
const CUT = minCut(NET, 0, 5)
const SOURCE_SIDE = new Set(CUT.partition[0])

/** A frame of the run: the flow on each edge and the path just augmented (residual arcs 2k forward, 2k + 1 back). */
type FlowFrame = { flow: number[]; value: number; path: number[]; pushed: number; done: boolean }

const keep = (s: MaxFlowState): FlowFrame => ({
  flow: NET.edges.map((_, k) => capacity(k) - (s.residual[2 * k] ?? 0)),
  value: s.value,
  path: [...s.last],
  pushed: s.pushed,
  done: s.pending.length === 0,
})

/** The nodes along a path of residual arcs, source first. */
const pathNodes = (path: readonly number[]): number[] =>
  path.length === 0
    ? []
    : [0, ...path.map((a) => ((a & 1) === 0 ? NET.edges[a >> 1]?.target : NET.edges[a >> 1]?.source) ?? 0)]

function describeFlow(s: FlowFrame): string {
  if (s.path.length === 0) return s.done ? 'no augmenting path: the flow is maximum' : 'no flow yet'
  const path = pathNodes(s.path)
    .map((v) => (NET_LABELS[v] ?? '').replace(/\$/g, ''))
    .join(' → ')
  return `augment ${formatValue(s.pushed)} along ${path}${s.done ? '; no augmenting path is left, so the flow is maximum' : ''}`
}

export function MaxFlowSpecimen() {
  const run = useMemo(() => frames(maxFlowAlgorithm(NET, 0, 5, { method: 'edmonds-karp' }), 100, keep), [])
  const playback = usePlayback(run.length, { fps: 1 })
  const step = Math.min(playback.frame, run.length - 1)
  const s = stateAt(run, step)
  // Arcs of the path just augmented: true when the edge is used forwards, false when its flow is cancelled.
  const onPath = new Map(s.path.map((a) => [a >> 1, (a & 1) === 0]))
  const nodesOnPath = new Set(pathNodes(s.path))
  const cut = (k: number) => {
    const e = NET.edges[k]
    return s.done && e !== undefined && SOURCE_SIDE.has(e.source) && !SOURCE_SIDE.has(e.target)
  }
  const cutCapacity = NET.edges.reduce((acc, _, k) => (cut(k) ? acc + capacity(k) : acc), 0)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Edmonds–Karp: augmenting paths and the minimum cut"
      purpose="The flow grows along shortest augmenting paths until none is left; the nodes the last search reaches then cut off saturated edges whose capacities sum to the flow."
      controls={
        <div className="w-full">
          <Player controller={playback} stamp={(f) => `augmentation ${f} of ${run.length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: describeFlow(s) },
        { label: 'flow value', value: formatValue(s.value) },
        ...(s.done ? [{ label: 'cut capacity', value: formatValue(cutCapacity) }] : []),
      ]}
      playback={playback}
      exportFormats={[]}
      caption="CLRS Figure 26.1, by omai-engine's maxFlowAlgorithm with method 'edmonds-karp'; edges are labelled flow/capacity. Each step pushes the bottleneck along a shortest augmenting path found by breadth-first search in the residual network (the path's nodes active, its edges heavier; a dashed edge has its flow cancelled by using it backwards). When the sink is out of reach, the nodes the last search reached (slot 0, from minCut) and the rest (slot 1) form a minimum cut: the highlighted saturated edges, whose capacities sum to the flow value."
    >
      <Framed
        footer={<Sequence label="path" ends="source first" items={pathNodes(s.path).map((v) => NET.labels[v] ?? '')} />}
      >
        <GraphPanel
          graph={NET}
          positions={NET_AT}
          scale={70}
          ariaLabel="Flow network (CLRS Figure 26.1)"
          nodeLabel={(v) => NET_LABELS[v]}
          nodeState={(v) => (s.done ? 'done' : nodesOnPath.has(v) ? 'active' : 'idle')}
          nodeTone={(v) => (s.done ? (SOURCE_SIDE.has(v) ? 0 : 1) : undefined)}
          edgeLabel={(k) => `${formatValue(s.flow[k] ?? 0)}/${capacity(k)}`}
          edgeState={(k) => (onPath.has(k) ? 'active' : (s.flow[k] ?? 0) > 0 ? 'done' : 'idle')}
          edgeHighlight={cut}
          edgeDashed={(k) => onPath.get(k) === false}
        />
      </Framed>
    </FigureFrame>
  )
}
