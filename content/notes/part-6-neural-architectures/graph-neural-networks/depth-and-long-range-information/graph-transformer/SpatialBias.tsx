import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber, interpolateColours } from 'omai-render/theme'
import { floydWarshall, graph } from 'omai-engine/graph'
import { attention } from 'omai-engine/nn'
import { matmul, take, tensor, toArray } from 'omai-engine/tensor'

// A 6-cycle (nodes 0-5) with a tail 5-6-7: hop distances from 0 to 5.
const EDGES: [number, number][] = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  [4, 5],
  [5, 0],
  [5, 6],
  [6, 7],
]
const N = 8
const GRAPH = graph(EDGES, { nodes: N })
/** Hop counts φ(i, j): unweighted all-pairs shortest paths. */
const DIST = toArray(floydWarshall(GRAPH, { weighted: false }).distance) as number[][]
const POS: [number, number][] = [
  ...Array.from({ length: 6 }, (_, i): [number, number] => [
    Math.cos((Math.PI / 3) * (i + 1)) * 1.2,
    Math.sin((Math.PI / 3) * (i + 1)) * 1.2,
  ]),
  [2.4, 0],
  [3.6, 0],
]
// Node 5 sits at angle 2π, on the right of the ring, where the tail attaches.
// Fixed node features and projections: the content part of the scores.
const FEATURES = tensor([
  [1.0, 0.2],
  [0.4, 0.9],
  [-0.6, 0.7],
  [-1.0, -0.1],
  [-0.3, -0.9],
  [0.6, -0.6],
  [0.9, 0.5],
  [-0.2, 1.1],
])
const W_QUERY = tensor([
  [1.2, 0.3],
  [-0.4, 1.0],
])
const W_KEY = tensor([
  [1.0, -0.2],
  [0.5, 1.1],
])
const W_VALUE = tensor([
  [1, 0],
  [0, 1],
])
const ZEROS = tensor(Array.from({ length: N }, () => [0, 0]))
const MAX_HOPS = Math.max(...DIST.flat())

const NODES = Array.from({ length: N }, (_, k) => k)

/** The drawn node nearest a point. */
const nearest = (p: readonly [number, number]) => {
  let best = 0
  for (let k = 1; k < N; k++)
    if (Math.hypot(POS[k][0] - p[0], POS[k][1] - p[1]) < Math.hypot(POS[best][0] - p[0], POS[best][1] - p[1])) best = k
  return best
}

/** One head of Graphormer attention on an 8-node graph, with a spatial bias that penalises distance beyond one hop. */
export function SpatialBias() {
  const { values: state, set } = useParams({ beta: 1.5, content: true as boolean, query: 7 })
  const t = useTokens()

  const result = useMemo(() => {
    // b(φ) = 0 for φ ≤ 1 and −β(φ − 1) beyond: β = 0 is global attention, large β attention over the 1-hop ball.
    const table = Array.from({ length: MAX_HOPS + 1 }, (_, d) => -state.beta * Math.max(0, d - 1))
    const h = state.content ? FEATURES : ZEROS
    // One Graphormer head: softmax(QKᵀ/√d + B)V with Q = H W_Q, K = H W_K, V = H W_V and B_ij = b(φ(i, j)).
    const { weights } = attention(matmul(h, W_QUERY), matmul(h, W_KEY), matmul(h, W_VALUE), {
      bias: take(tensor(table), DIST),
    })
    return { table, weights: toArray(weights) as number[][] }
  }, [state.beta, state.content])

  const i = Math.round(state.query)
  const row = result.weights[i]
  const near = row.reduce((s, w, j) => s + (DIST[i][j] <= 1 ? w : 0), 0)
  const far = row.reduce((s, w, j) => s + (DIST[i][j] >= 3 ? w : 0), 0)
  const entropy = -row.reduce((s, w) => s + (w > 0 ? w * Math.log(w) : 0), 0)

  const buildGraph = useCallback(
    (fig: Figure) => {
      const top = Math.max(...row)
      const sets: PointSet[] = [
        // The query: an ink disc under its node, so it shows as a ring.
        { name: 'query', x: [POS[i][0]], y: [POS[i][1]], colour: t.fg, size: 26 },
        ...POS.map((p, k) => ({
          name: 'nodes',
          x: [p[0]],
          y: [p[1]],
          colour: interpolateColours(palette.sequential, top > 0 ? row[k] / top : 0),
          labels: [`${k}: ${row[k].toFixed(2)}`],
          labelColour: t.fg,
          size: 16,
        })),
      ]
      return cartesian(
        [
          lines([
            {
              name: 'edges',
              x: EDGES.flatMap(([a, b]) => [POS[a][0], POS[b][0], NaN]),
              y: EDGES.flatMap(([a, b]) => [POS[a][1], POS[b][1], NaN]),
              colour: t.fgSecondary,
              width: 1.5,
            },
          ]),
          points(sets),
        ],
        {
          figure: fig,
          title: `attention of node ${i}`,
          aspect: 'equal',
          legend: false,
          x: { show: false, splitLine: false, limits: [-1.8, 4.2] },
          y: { show: false, splitLine: false, limits: [-1.7, 1.7] },
        },
      )
    },
    [row, i, t],
  )
  const matrix = useMemo(
    () =>
      // Rows flipped so that query 0 is the top row; the row axis counts from the top.
      heatmap([...result.weights].reverse(), {
        x: NODES,
        y: NODES,
        smooth: 'cells',
        range: [0, 1],
        ramp: palette.sequential,
        label: 'weight',
        cellText: (v, r, c) => `query ${N - 1 - r}, key ${c}: ${v.toFixed(3)}`,
      }),
    [result.weights],
  )
  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian([matrix], {
        figure: fig,
        title: 'attention matrix',
        x: { label: 'key node j', limits: [-0.5, N - 0.5], ticks: { interval: 1 } },
        y: {
          label: 'query node i',
          limits: [-0.5, N - 0.5],
          ticks: { interval: 1 },
          format: (v: number) => (Number.isInteger(v) ? String(N - 1 - v) : ''),
        },
      }),
    [matrix],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Attention with a shortest-path bias"
      controls={
        <>
          <NumberField
            label="bias slope $\beta$"
            value={state.beta}
            onChange={(v) => set({ beta: v })}
            min={0}
            max={6}
            step={0.1}
          />
          <Toggle
            label="content scores $q_i^\top k_j / \sqrt{d}$"
            value={state.content}
            onChange={(v) => set({ content: v })}
          />
        </>
      }
      readouts={[
        {
          label: 'bias $b(\\varphi)$ for $\\varphi = 0, \\dots, 5$',
          value: result.table.map((b) => formatNumber(b)).join(', '),
        },
        { label: `weight of node ${i} on itself and its neighbours`, value: formatNumber(near) },
        { label: `weight of node ${i} on nodes 3 or more hops away`, value: formatNumber(far) },
        { label: 'entropy of the row (nats; uniform = 2.08)', value: formatNumber(entropy) },
      ]}
      caption="A 6-cycle with a two-node tail, so shortest-path distances run from 0 to 5. Every node attends to every node; the score of the pair $(i, j)$ is the content term $q_i^\top k_j / \sqrt{d}$ plus a bias $b(\varphi)$ that depends only on their distance $\varphi$: zero up to one hop and $-\beta$ per extra hop. Left: the graph, each node coloured and labelled by the attention weight the query node $i$ puts on it; drag the ringed query to another node. Right: the whole 8 × 8 attention matrix, one row per query. At $\beta = 0$ the graph plays no part and the weights follow the features alone. As $\beta$ grows, weight moves onto each node's 1-hop neighbourhood, and for large $\beta$ the layer becomes attention restricted to neighbours, as in a graph attention network. Switch the content scores off to see the bias alone."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={430 / 300}
          build={buildGraph}
          overlay={
            <DraggablePoints
              points={[POS[i]]}
              colour={t.tab0}
              labels={['i']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ query: nearest(p) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={290 / 300} build={buildMatrix} />
      </div>
    </FigureFrame>
  )
}
