import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { adjacencyMatrix, balancedTree, bfs, cycleGraph, gridGraph, type Graph } from 'omai-engine/graph'
import { Generator, keyFromPath } from 'omai-engine/random'
import { take, toArray, toFlat } from 'omai-engine/tensor'
import {
  bareChart,
  cellEdges,
  columnAxis,
  matrixAxis,
  matrixLayer,
  segmentsCurve,
  slotColour,
} from '../../_shared/graph-drawing'
import { circleLayout, drawingRange, useRunPlayback } from '../_shared/figure-helpers'

/** Panels 300 px high at a half-page width. */
const ASPECT = 352 / 300

type Kind = 'grid' | 'cycle' | 'tree'
const GRAPHS: { value: Kind; label: string }[] = [
  { value: 'grid', label: '3 × 4 grid' },
  { value: 'cycle', label: '10-cycle' },
  { value: 'tree', label: 'binary tree of depth 3' },
]

/** The graph and its drawing positions. */
function graphOf(kind: Kind): { g: Graph; pos: [number, number][] } {
  if (kind === 'grid') {
    const g = gridGraph(3, 4)
    return { g, pos: Array.from({ length: 12 }, (_, v) => [v % 4, -Math.floor(v / 4)] as [number, number]) }
  }
  if (kind === 'cycle') return { g: cycleGraph(10), pos: circleLayout(10, 0, 0, 1.6) }
  const g = balancedTree(2, 3)
  const pos = Array.from({ length: g.n }, (_, v) => {
    const depth = Math.floor(Math.log2(v + 1))
    const k = v + 1 - 2 ** depth
    return [((k + 0.5) / 2 ** depth) * 6 - 3, -depth] as [number, number]
  })
  return { g, pos }
}

type Ordering = 'bfs' | 'random'
const ORDERINGS: { value: Ordering; label: string }[] = [
  { value: 'bfs', label: 'breadth-first from a root' },
  { value: 'random', label: 'random' },
]

/** GraphRNN's sequence view: a graph built node by node, each new node choosing its edges to the nodes before it. */
export function SequenceGeneration() {
  const { values: state, set } = useParams({
    graph: 'grid' as Kind,
    ordering: 'bfs' as Ordering,
    root: 0,
    seed: 1,
  })
  const { graph, ordering, root, seed } = state
  const t = useTokens()

  const model = useMemo(() => {
    const { g, pos } = graphOf(graph)
    const n = g.n
    const start = Math.min(root, n - 1)
    // Breadth-first from the root (every graph here is connected, so the search reaches all nodes).
    const order =
      ordering === 'bfs'
        ? bfs(g, start).order
        : toFlat(new Generator(keyFromPath(0, 'graph-sequence', seed)).permutation(n))
    // The adjacency sequence: the adjacency reordered by position, row i cut to the earlier positions j < i.
    const reordered = toArray(take(take(adjacencyMatrix(g, { weighted: false }), order, 0), order, 1)) as number[][]
    const rows = reordered.map((r, i) => r.slice(0, i))
    // The bandwidth M: the largest step back i - j that any edge reaches.
    const bandwidth = Math.max(0, ...rows.map((r, i) => (r.indexOf(1) < 0 ? 0 : i - r.indexOf(1))))
    return { g, pos, n, order, rows, bandwidth, range: drawingRange([{ pos, edges: [] }], 0.5) }
  }, [graph, ordering, root, seed])
  const pb = useRunPlayback(model, model.n + 1)
  const { g, pos, n, order, rows, bandwidth } = model
  const placed = Math.min(pb.frame, n) // nodes at positions 0 … placed − 1 are placed
  const newest = placed > 0 ? order[placed - 1] : -1
  const added = placed > 0 ? rows[placed - 1].flatMap((x, j) => (x ? [j] : [])) : []

  const buildGraph = useCallback(
    (fig: Figure) => {
      const positionOf = new Map(order.map((v, i) => [v, i]))
      const at = (v: number) => positionOf.get(v) ?? n
      const shown = g.edges.filter((e) => at(e.source) < placed && at(e.target) < placed)
      const isNew = (e: (typeof g.edges)[number]) => e.source === newest || e.target === newest
      const seg = (es: typeof g.edges) => segmentsCurve(es.map((e) => ({ from: pos[e.source], to: pos[e.target] })))
      const oldEdges = shown.filter((e) => !isNew(e))
      const newEdges = shown.filter(isNew)
      const placedNodes = order.slice(0, placed)
      const waiting = order.slice(placed)
      const sets: PointSet[] = []
      if (newest >= 0) sets.push({ name: 'newest', x: [pos[newest][0]], y: [pos[newest][1]], colour: t.fg, size: 22 })
      if (waiting.length > 0)
        sets.push({
          name: 'still to come',
          x: waiting.map((v) => pos[v][0]),
          y: waiting.map((v) => pos[v][1]),
          colour: t.muted,
          size: 10,
        })
      if (placedNodes.length > 0)
        sets.push({
          name: 'placed',
          x: placedNodes.map((v) => pos[v][0]),
          y: placedNodes.map((v) => pos[v][1]),
          colour: slotColour(t, 0),
          labels: placedNodes.map((v) => String(at(v))),
          labelColour: t.fg,
          size: 14,
        })
      return bareChart(
        fig,
        [
          lines([
            ...(oldEdges.length > 0 ? [{ name: 'edges', ...seg(oldEdges), colour: t.muted, width: 1.5 }] : []),
            ...(newEdges.length > 0 ? [{ name: 'new edges', ...seg(newEdges), colour: t.fg, width: 3.5 }] : []),
          ]),
          ...(sets.length > 0 ? [points(sets)] : []),
        ],
        model.range,
        { title: 'graph so far' },
      )
    },
    [g, pos, n, order, placed, newest, model.range, t],
  )

  const buildSequence = useCallback(
    (fig: Figure) => {
      // The lower triangle of the reordered adjacency, rows filled up to the current step; the rest left empty.
      const z = Array.from({ length: n }, (_, i) =>
        Array.from({ length: n }, (_, j) => (j < i && i < placed ? rows[i][j] : Number.NaN)),
      )
      // The band edge, from (j = −0.5, i = M) to (j = n − 1 − M, i = n − 0.5), with row 0 drawn at the top.
      const band =
        bandwidth > 0
          ? [
              {
                name: 'band edge',
                ...segmentsCurve([{ from: [-0.5, n - 1 - bandwidth], to: [n - 1 - bandwidth, -0.5] }]),
                colour: t.fg,
                dash: 'dashed' as const,
              },
            ]
          : []
      return cartesian(
        [
          matrixLayer(z, {
            ramp: [t.grid, slotColour(t, 0)],
            range: [0, 1],
            colourBar: false,
            label: 'edge',
            cellText: (v, i, j) => `position ${i}, earlier position ${j}: ${v ? 'edge' : 'no edge'}`,
          }),
          lines([{ name: 'cells', ...cellEdges(n, n), colour: t.grid, width: 0.5 }, ...band]),
        ],
        {
          figure: fig,
          title: 'adjacency sequence $S$ (lower triangle)',
          legend: false,
          x: columnAxis(n, 'earlier position j'),
          y: matrixAxis(n, 'position i'),
        },
      )
    },
    [n, placed, rows, bandwidth, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Generating a graph one node at a time"
      playback={pb}
      controls={
        <>
          <Select label="graph" value={graph} options={GRAPHS} onChange={(v) => set({ graph: v })} />
          <Select label="node ordering" value={ordering} options={ORDERINGS} onChange={(v) => set({ ordering: v })} />
          <NumberField
            label="root node (breadth-first)"
            value={root}
            onChange={(v) => set({ root: v })}
            min={0}
            max={14}
            step={1}
            integer
          />
          <NumberField
            label="seed (random ordering)"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={pb} stamp={(s) => (s === 0 ? 'empty graph' : `${s} of ${n} nodes`)} />
          </div>
        </>
      }
      caption={`An autoregressive generator such as GraphRNN builds a graph by adding nodes in some order; with each new node it decides, for every node already placed, whether to join them. The decisions for node $i$ form row $i$ of the lower triangle of the adjacency matrix in that order (right; filled cells are edges, empty cells non-edges, unfilled rows still to come). Left: the graph so far, with the newest node's edges drawn thick and nodes still to come muted. Under a breadth-first ordering every edge reaches back at most $M$ positions (the dashed line marks the band), so the generator only has to predict the last $M$ entries of each row; under a random ordering edges reach anywhere and $M$ grows towards $n - 1$. Step through the construction with the player; change the graph, the ordering, the root or the seed.`}
      readouts={[
        { label: 'newest node', value: placed > 0 ? `${newest} (position ${placed - 1})` : '·' },
        { label: 'its edges back to positions', value: added.length ? added.join(', ') : 'none' },
        { label: 'bandwidth $M$ of this ordering', value: String(bandwidth) },
        {
          label: 'entries to predict: all, within the band',
          value: `${(n * (n - 1)) / 2}, ${Array.from({ length: n }, (_, i) => Math.min(i, bandwidth)).reduce((a, b) => a + b, 0)}`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildGraph} />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildSequence} />
      </div>
    </FigureFrame>
  )
}
