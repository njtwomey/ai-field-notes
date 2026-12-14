import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { adjacencyMatrix, graph } from 'omai-engine/graph'
import { gcnConv } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { matmul, tanh, tensor, toArray, toFlat } from 'omai-engine/tensor'
import {
  bareChart,
  cellEdges,
  colouredNodes,
  columnAxis,
  divergingColour,
  edgeCurve,
  matrixAxis,
  matrixLayer,
  SEQUENTIAL,
} from '../../_shared/graph-drawing'

// The worked example's graph: a triangle 1–2–3, the edge 3–4, and two leaves 5 and 6 on node 4 (0-based here).
const N = 6
const EDGES: [number, number][] = [
  [0, 1],
  [0, 2],
  [1, 2],
  [2, 3],
  [3, 4],
  [3, 5],
]
const FEATURES = [
  [1, 0],
  [0, 1],
  [1, 1],
  [2, 0],
  [0, 2],
  [1, 0],
]
// Drawing positions belong to the nodes themselves, so a node stays where it is when its label changes.
const POSITIONS: [number, number][] = [
  [0, 1],
  [0, -1],
  [1.2, 0],
  [2.6, 0],
  [3.6, 1],
  [3.6, -1],
]
// Where each node's label goes: above the two nodes on the 3–4 edge, to the right elsewhere, so no label sits on an edge.
const SIDES = ['right', 'right', 'top', 'top', 'right', 'right'] as const
const INDEX = Array.from({ length: N }, (_, i) => i + 1)

// One sum-aggregation graph convolution, (A + I) X W, with a fixed W that subtracts the second feature from the first
// (omai's layout: the weight is [out, in]).
const W_GCN = [[1, -1]]
// A fixed random two-layer perceptron on the 36 adjacency entries and the 12 feature entries, flattened in label order.
const MLP_KEY = 'gnn-foundations/permutation/mlp'
const W1 = new Generator(keyFromPath(0, MLP_KEY, 'w1')).normal([N * N + 2 * N, 16], 0, 1 / Math.sqrt(N * N + 2 * N))
const W2 = new Generator(keyFromPath(0, MLP_KEY, 'w2')).normal([16, N], 0, 0.5)

/** The graph, features and outputs under the labelling `order` (order[new label] = node). */
function labelled(order: number[]) {
  const labelOf = new Array<number>(N)
  order.forEach((node, label) => (labelOf[node] = label))
  const edges = EDGES.map(([a, b]) => [labelOf[a], labelOf[b]] as [number, number])
  const g = graph(edges, { nodes: N })
  const x = order.map((node) => FEATURES[node])
  const a = toArray(adjacencyMatrix(g)) as number[][]
  // Messages run both ways along each undirected edge: the edge index lists every edge in each direction.
  const edgeIndex = [
    [...edges.map(([i]) => i), ...edges.map(([, j]) => j)],
    [...edges.map(([, j]) => j), ...edges.map(([i]) => i)],
  ]
  const gcn = toFlat(gcnConv(x, edgeIndex, W_GCN, { normalize: false }))
  const input = tensor([[...a.flat(), ...x.flat()]])
  const mlp = toFlat(matmul(tanh(matmul(input, W1)), W2))
  return { labelOf, a, gcn, mlp }
}

const IDENTITY = Array.from({ length: N }, (_, i) => i)
const ORIGINAL = labelled(IDENTITY)

const EDGE_CURVE = edgeCurve(POSITIONS, EDGES)
const CELL_EDGES = cellEdges(N, N)
const GRAPH_RANGE = { x: [-0.6, 4.2] as [number, number], y: [-1.5, 1.5] as [number, number] }
const LABEL_LIMITS: [number, number] = [0.5, N + 0.5]
/** Panels 260 px high at a half-page width. */
const ASPECT = 352 / 260

/**
 * The same graph under different node labellings: the adjacency matrix and the feature rows are permuted, a graph
 * convolution's outputs are permuted with them, and a perceptron on the flattened matrix gives unrelated outputs.
 */
export function PermutationEquivariance() {
  const { values, set } = useParams({ relabelling: 0 })
  const { relabelling } = values
  const t = useTokens()
  const order = useMemo(
    () =>
      relabelling === 0
        ? IDENTITY
        : toFlat(new Generator(keyFromPath(0, `gnn-foundations/permutation/${relabelling}`)).permutation(N)),
    [relabelling],
  )
  const now = useMemo(() => labelled(order), [order])
  // What an equivariant layer must output: the original outputs, moved to each node's new label.
  const expectedGcn = useMemo(() => order.map((node) => ORIGINAL.gcn[node]), [order])
  const expectedMlp = useMemo(() => order.map((node) => ORIGINAL.mlp[node]), [order])
  const gap = (a: number[], b: number[]) => Math.max(...a.map((v, i) => Math.abs(v - b[i])))
  const mlpLimits = useHeldRange(fitRange([0, ...now.mlp, ...expectedMlp]))

  const buildGraph = useCallback(
    (fig: Figure) => {
      const bound = Math.max(...ORIGINAL.gcn.map(Math.abs))
      // Node colour: its GCN output, read at its current label.
      const colours = POSITIONS.map((_, node) => divergingColour(t.mode, (now.gcn[now.labelOf[node]] / bound + 1) / 2))
      const labels = POSITIONS.map((_, node) => String(now.labelOf[node] + 1))
      return bareChart(
        fig,
        [
          lines([{ name: 'edges', ...EDGE_CURVE, colour: t.muted, width: 2 }]),
          points(
            colouredNodes(POSITIONS, colours, { name: 'node', size: 18, labels, labelColour: t.fg }).map(
              (set, node) => ({
                ...set,
                labelPosition: SIDES[node],
              }),
            ),
          ),
        ],
        GRAPH_RANGE,
        { title: 'graph (colour: GCN output)' },
      )
    },
    [now, t],
  )
  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          matrixLayer(now.a, {
            ramp: SEQUENTIAL,
            range: [0, 1],
            label: '$A_{ij}$',
            cellText: (v, i, j) => `A${i + 1},${j + 1} = ${v}`,
          }),
          lines([{ ...CELL_EDGES, colour: t.muted, width: 1 }]),
        ],
        {
          figure: fig,
          title: 'adjacency matrix $A$',
          aspect: 'equal',
          legend: false,
          x: columnAxis(N, 'column j', 1),
          y: matrixAxis(N, 'row i', 1),
        },
      ),
    [now, t],
  )
  const outputChart = useCallback(
    (bars: readonly number[], expected: readonly number[], colour: string, title: string, y: object) => (fig: Figure) =>
      cartesian(
        [
          columns([{ x: INDEX, height: bars, width: 0.8, name: 'output at label', colour, opacity: 1 }]),
          points([{ name: 'original output, relabelled', x: INDEX, y: expected, colour: t.fg, size: 8 }]),
        ],
        { figure: fig, title, x: { label: 'node label', limits: LABEL_LIMITS, ticks: { interval: 1 } }, y },
      ),
    [t],
  )
  const buildGcn = useMemo(
    () => outputChart(now.gcn, expectedGcn, t.tab0, 'graph convolution', { label: 'GCN output', limits: [-1.5, 3.5] }),
    [outputChart, now, expectedGcn, t],
  )
  const buildMlp = useMemo(
    () =>
      outputChart(now.mlp, expectedMlp, t.tab1, 'perceptron on flattened A and X', {
        label: 'MLP output',
        limits: mlpLimits,
      }),
    [outputChart, now, expectedMlp, mlpLimits, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Relabelling the nodes of one graph"
      controls={
        <NumberField
          label="relabelling (0 = original labels)"
          value={relabelling}
          onChange={(v) => set({ relabelling: v })}
          min={0}
          max={999}
          step={1}
          integer
        />
      }
      caption={`One graph on ${N} nodes with 2-dimensional features, under a labelling chosen by the relabelling number (0 keeps the labels of the worked example). Top left: the graph, each node at a fixed place, numbered by its current label and coloured by the output of one graph convolution $(A + I)XW$. Top right: the adjacency matrix in the current labelling; it changes with every relabelling. Bottom: the outputs at each label (bars) and the original outputs moved to the nodes' new labels (ink dots). The graph convolution's bars always sit on the dots: it is permutation equivariant. A perceptron on the flattened adjacency matrix and features has fixed weights per position, so its outputs change when the same graph is listed in another order.`}
      readouts={[
        { label: 'GCN: $\\max |F(PX, PAP^\\top) - P F(X, A)|$', value: formatNumber(gap(now.gcn, expectedGcn)) },
        { label: 'MLP: $\\max |F(PX, PAP^\\top) - P F(X, A)|$', value: formatNumber(gap(now.mlp, expectedMlp)) },
        { label: 'node order (labels 1–6 hold nodes)', value: order.map((v) => v + 1).join(' ') },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildGraph} />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildMatrix} />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildGcn} />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildMlp} />
      </div>
    </FigureFrame>
  )
}
