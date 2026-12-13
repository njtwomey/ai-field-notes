import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, polygons, type PointSet, type Polygon } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { degree, graph } from 'omai-engine/graph'
import { gcnConv } from 'omai-engine/nn'
import { toFlat } from 'omai-engine/tensor'
import { bareChart, cellEdges, columnAxis, matrixAxis, segmentsCurve, slotColour } from '../../_shared/graph-drawing'

type Side = 'top' | 'bottom' | 'right'
/** `sides`: where each node's number goes, off its edges. */
type Small = { name: string; edges: [number, number][]; positions: [number, number][]; sides: Side[] }

// Three small graphs, each drawn in a unit box and placed side by side.
const GRAPHS: Small[] = [
  {
    name: 'triangle',
    edges: [
      [0, 1],
      [1, 2],
      [0, 2],
    ],
    positions: [
      [0, 0],
      [1, 0],
      [0.5, 0.87],
    ],
    sides: ['bottom', 'bottom', 'top'],
  },
  {
    name: 'path',
    edges: [
      [0, 1],
      [1, 2],
      [2, 3],
    ],
    positions: [
      [0, 0],
      [0.33, 0.6],
      [0.67, 0],
      [1, 0.6],
    ],
    sides: ['bottom', 'top', 'bottom', 'top'],
  },
  {
    name: 'star',
    edges: [
      [0, 1],
      [0, 2],
      [0, 3],
    ],
    positions: [
      [0.5, 0.4],
      [0, 0],
      [1, 0],
      [0.5, 1],
    ],
    sides: ['right', 'bottom', 'bottom', 'top'],
  },
]
const SPACING = 1.6

/** The first `count` graphs as one disconnected graph: offsets, the block-diagonal adjacency and the batch vector. */
function batch(count: number) {
  const parts = GRAPHS.slice(0, count)
  const offsets: number[] = []
  let total = 0
  for (const p of parts) {
    offsets.push(total)
    total += p.positions.length
  }
  const edges = parts.flatMap((p, b) => p.edges.map(([i, j]) => [i + offsets[b], j + offsets[b]] as [number, number]))
  const membership = parts.flatMap((p, b) => p.positions.map(() => b))
  const xs = parts.flatMap((p, b) => p.positions.map(([x]) => x + b * SPACING))
  const ys = parts.flatMap((p) => p.positions.map(([, y]) => y))
  const sides = parts.flatMap((p) => p.sides)
  const segments = edges.map(([i, j]) => ({ from: [xs[i], ys[i]] as const, to: [xs[j], ys[j]] as const }))
  return { parts, offsets, total, edges, membership, xs, ys, sides, segments }
}

/** A graph convolution with symmetric normalisation on one scalar feature (the node's degree). */
function gcn(nodes: number, edges: [number, number][]): number[] {
  const h = degree(graph(edges, { nodes })).map((d) => [d])
  // Messages run both ways along each undirected edge: the edge index lists every edge in each direction.
  const edgeIndex = [
    [...edges.map(([i]) => i), ...edges.map(([, j]) => j)],
    [...edges.map(([, j]) => j), ...edges.map(([i]) => i)],
  ]
  return toFlat(gcnConv(h, edgeIndex, [[1]]))
}

/** Panels 260 px high at a half-page width. */
const ASPECT = 352 / 260
const GRAPH_RANGE = {
  x: [-0.3, GRAPHS.length * SPACING - 0.3] as [number, number],
  y: [-0.3, 1.3] as [number, number],
}

/**
 * Batching graphs for a graph network: the graphs become the connected components of one graph, whose adjacency
 * matrix is block diagonal, so one layer call processes all of them and gives each graph the output it would get alone.
 */
export function BlockDiagonalBatch() {
  const { values, set } = useParams({ graphs: 3 })
  const t = useTokens()
  const b = useMemo(() => batch(values.graphs), [values.graphs])
  const together = useMemo(() => gcn(b.total, b.edges), [b])
  const separately = useMemo(() => b.parts.flatMap((p) => gcn(p.positions.length, p.edges)), [b])
  const gap = Math.max(...together.map((v, i) => Math.abs(v - separately[i])))

  const buildGraphs = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = b.parts.map((p, k) => {
        const nodes = b.membership.flatMap((m, v) => (m === k ? [v] : []))
        return {
          name: p.name,
          x: nodes.map((v) => b.xs[v]),
          y: nodes.map((v) => b.ys[v]),
          colour: slotColour(t, k),
          size: 14,
        }
      })
      // Node numbers on the side of each node that no edge leaves from (a number to the right sat on the edges).
      const labelSets: PointSet[] = (['bottom', 'top', 'right'] as const).flatMap((side) => {
        const nodes = b.xs.flatMap((_, v) => (b.sides[v] === side ? [v] : []))
        return nodes.length === 0
          ? []
          : [
              {
                name: `__numbers-${side}`,
                x: nodes.map((v) => b.xs[v]),
                y: nodes.map((v) => b.ys[v]),
                labels: nodes.map((v) => String(v + 1)),
                labelPosition: side,
                labelOffset: (side === 'bottom' ? [0, 10] : side === 'top' ? [0, -10] : [8, 0]) as [number, number],
                labelColour: t.fg,
                symbol: 'none' as const,
              },
            ]
      })
      return bareChart(
        fig,
        [
          lines([{ name: 'edges', ...segmentsCurve(b.segments), colour: t.muted, width: 2 }]),
          points(sets),
          points(labelSets),
        ],
        GRAPH_RANGE,
        { title: 'the graphs, numbered as one batch', legend: true },
      )
    },
    [b, t],
  )
  const buildMatrix = useCallback(
    (fig: Figure) => {
      const n = b.total
      // Row i of the matrix sits at y = n − 1 − i (row 1 at the top), column j at x = j.
      const cell = (i: number, j: number, k: number): Polygon => ({
        name: b.parts[k].name,
        colour: slotColour(t, k),
        opacity: 1,
        edges: false,
        points: [
          [j - 0.5, n - 1 - i - 0.5],
          [j + 0.5, n - 1 - i - 0.5],
          [j + 0.5, n - 1 - i + 0.5],
          [j - 0.5, n - 1 - i + 0.5],
        ],
      })
      const cells = b.edges.flatMap(([i, j]) => [cell(i, j, b.membership[i]), cell(j, i, b.membership[i])])
      const blocks = b.offsets.flatMap((o, k) => {
        const lo = o - 0.5
        const hi = o + b.parts[k].positions.length - 0.5
        const [top, bottom] = [n - 1 - lo, n - 1 - hi]
        return [
          { from: [lo, top] as const, to: [hi, top] as const },
          { from: [hi, top] as const, to: [hi, bottom] as const },
          { from: [hi, bottom] as const, to: [lo, bottom] as const },
          { from: [lo, bottom] as const, to: [lo, top] as const },
        ]
      })
      return cartesian(
        [
          polygons(cells),
          lines([
            { ...cellEdges(n, n), colour: t.muted, width: 1 },
            { ...segmentsCurve(blocks), colour: t.fg, width: 2 },
          ]),
        ],
        {
          figure: fig,
          title: 'batch adjacency matrix',
          aspect: 'equal',
          // 9 px column numbers: at 10 px the two-digit ones overlap their neighbours and one is hidden.
          x: { ...columnAxis(n, 'column j', 1), ticks: { interval: 1, fontSize: 9 } },
          y: matrixAxis(n, 'row i', 1),
        },
      )
    },
    [b, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A batch of graphs is one block-diagonal graph"
      controls={
        <NumberField
          label="graphs in the batch"
          value={values.graphs}
          onChange={(v) => set({ graphs: v })}
          min={1}
          max={GRAPHS.length}
          step={1}
          integer
        />
      }
      caption={`A batch of up to ${GRAPHS.length} small graphs (a triangle, a path and a star). The batch numbers their nodes consecutively and keeps every edge inside its own graph, so the batch is one graph with one connected component per input graph. Its adjacency matrix (right) is block diagonal: each coloured block is one graph's adjacency matrix and every entry between graphs is zero. A batch vector records which graph each node belongs to, for the readout. A graph convolution applied once to the batch gives every node the value it gets when its graph is processed alone; the readout reports the largest difference.`}
      readouts={[
        { label: 'nodes / edges in the batch', value: `${b.total} / ${b.edges.length}` },
        { label: 'batch vector', value: b.membership.join(' ') },
        { label: 'non-zero entries of the batch adjacency', value: `${2 * b.edges.length} of ${b.total * b.total}` },
        { label: 'max |batched − separate| GCN output', value: formatNumber(gap) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildGraphs} />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildMatrix} />
      </div>
    </FigureFrame>
  )
}
