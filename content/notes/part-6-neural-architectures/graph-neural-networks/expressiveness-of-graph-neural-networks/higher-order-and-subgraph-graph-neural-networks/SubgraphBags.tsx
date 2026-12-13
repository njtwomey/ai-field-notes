import { useCallback, useEffect, useMemo } from 'react'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, Player, ResponsiveChart, useParams, usePlayback, useTokens, Select } from 'omai-render/react'
import { drawingRange, graphChart, graphLayers } from '../_shared/graph-layers'
import { pairById, PAIRS, type Drawn } from '../_shared/graph-pairs'
import {
  folkloreWeisfeilerLehman2,
  refine,
  type Subgraph,
  subgraphWeisfeilerLeman,
  type SubgraphPolicy,
} from '../_shared/wl-graphs'

const PAIR_OPTIONS = PAIRS.map((p) => ({ value: p.id, label: p.label }))
const POLICIES: { value: SubgraphPolicy; label: string }[] = [
  { value: 'node-deleted', label: 'node-deleted' },
  { value: 'edge-deleted', label: 'edge-deleted' },
  { value: 'ego', label: 'ego network, depth 1, root marked' },
]

/** Indices of the drawing's edges that the subgraph no longer has. */
function removed(d: Drawn, s: Subgraph): Set<number> {
  const kept = new Set(s.edges.map(([a, b]) => `${Math.min(a, b)}-${Math.max(a, b)}`))
  const out = new Set<number>()
  d.edges.forEach(([a, b], k) => {
    if (!kept.has(`${Math.min(a, b)}-${Math.max(a, b)}`)) out.add(k)
  })
  return out
}

const verdict = (round: number) => (round >= 0 ? 'separated' : 'tied')

/** Bags of subgraphs of two graphs, each refined by 1-WL, against 1-WL and 2-FWL on the whole graphs. */
export function SubgraphBags() {
  const { values, set } = useParams({ pair: 'hexagon-triangles', policy: 'node-deleted' as SubgraphPolicy })
  const pair = pairById(values.pair)
  const t = useTokens()
  const bags = useMemo(() => subgraphWeisfeilerLeman([pair.left, pair.right], values.policy), [pair, values.policy])
  const whole = useMemo(
    () => ({
      wl: refine([pair.left.graph, pair.right.graph]).distinguishedAt,
      fwl: folkloreWeisfeilerLehman2([pair.left.graph, pair.right.graph]).distinguishedAt,
    }),
    [pair],
  )
  const count = Math.min(bags.subgraphs[0].length, bags.subgraphs[1].length)
  const pb = usePlayback(count, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [bags, pause, seek])
  const i = Math.min(pb.frame, count - 1)
  const sl = bags.subgraphs[0][i]
  const sr = bags.subgraphs[1][i]
  const shown = useMemo(() => refine([sl.graph, sr.graph], [sl.initial, sr.initial]), [sl, sr])
  const last = shown.colours[shown.colours.length - 1]
  const classes = shown.classes[shown.classes.length - 1]
  const range = useMemo(() => drawingRange([pair.left, pair.right]), [pair])
  const panel = useCallback(
    (k: 0 | 1) => (fig: Figure) => {
      const d = k === 0 ? pair.left : pair.right
      const s = k === 0 ? sl : sr
      const layers = graphLayers(d, t, {
        classes: last[k],
        classNames: Array.from({ length: classes }, (_, c) => `colour ${c + 1}`),
        labels: last[k].map((c) => String(c + 1)),
        removedEdges: removed(d, s),
        marked: s.node >= 0 ? [s.node] : [],
      })
      return graphChart(fig, layers, range, d.name)
    },
    [pair, sl, sr, last, classes, t, range],
  )
  const buildLeft = useMemo(() => panel(0), [panel])
  const buildRight = useMemo(() => panel(1), [panel])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bags of subgraphs refined by colour refinement"
      playback={pb}
      controls={
        <>
          <Select
            label="pair of graphs"
            value={values.pair}
            options={PAIR_OPTIONS}
            onChange={(v) => set({ pair: v })}
          />
          <Select
            label="subgraph policy"
            value={values.policy}
            options={POLICIES}
            onChange={(v) => set({ policy: v })}
          />
          <div className="w-full">
            <Player controller={pb} stamp={(k) => `subgraph ${k + 1}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'whole graphs: 1-WL', value: verdict(whole.wl) },
        { label: 'whole graphs: 2-FWL (as strong as 3-WL)', value: verdict(whole.fwl) },
        { label: 'subgraphs per graph', value: String(count) },
        {
          label: 'this pair of subgraphs',
          value: shown.distinguishedAt >= 0 ? 'histograms differ' : 'histograms equal',
        },
        { label: 'the two bags (DS-WL)', value: bags.distinguished ? 'separated' : 'tied' },
      ]}
      caption={`${pair.note} The policy turns each graph into a bag of subgraphs on the same nodes: delete one node's edges (ringed node), delete one edge (dashed), or keep the edges within one hop of a root (ringed, given its own initial colour). Step through the subgraphs with the player; nodes show the stable colour-refinement colours of the two subgraphs shown, with one shared palette. The bags are compared as multisets of stable colour histograms. Node deletion separates the first three pairs, depth-1 ego networks miss decalin and bicyclopentyl, and only edge deletion separates the two strongly regular graphs, which even 2-FWL ties.`}
    >
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildLeft} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildRight} />
      </div>
    </FigureFrame>
  )
}
