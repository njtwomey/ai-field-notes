import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gatConv } from 'omai-engine/nn'
import { toArray, toFlat } from 'omai-engine/tensor'
import { type Arrow, arrowLayers, bareChart } from '../../_shared/graph-drawing'

const NAMES = ['A', 'B', 'C', 'D', 'E', 'F']
// Node features z_j (the map W is the identity, so z = h), and a drawing of the graph.
const FEATURES: [number, number][] = [
  [1, 0],
  [0, 1],
  [-1, 0.5],
  [0.5, -1],
  [1.5, 1],
  [-0.5, -0.5],
]
const LAYOUT: [number, number][] = [
  [0, 2],
  [1.6, 1],
  [-1.6, 1],
  [1.6, -1],
  [0, 0.4],
  [0, -1],
]
const EDGES: [number, number][] = [
  [0, 1],
  [0, 2],
  [0, 4],
  [1, 4],
  [1, 3],
  [2, 5],
  [3, 5],
  [4, 5],
]
/** The undirected edges as an edge index [2, E], each edge listed once each way (omai's GAT adds the self-loops). */
const EDGE_INDEX = [
  [...EDGES.map(([a]) => a), ...EDGES.map(([, b]) => b)],
  [...EDGES.map(([, b]) => b), ...EDGES.map(([a]) => a)],
]
const IDENTITY = [
  [1, 0],
  [0, 1],
]
type Variant = 'gat' | 'v2'
const VARIANTS: { value: Variant; label: string }[] = [
  { value: 'gat', label: 'GAT: $\\mathrm{LeakyReLU}(a^\\top(z_i + z_j))$' },
  { value: 'v2', label: 'GATv2: $a^\\top \\mathrm{LeakyReLU}(z_i + z_j)$' },
]
const QUERIES = NAMES.map((n, i) => ({ value: i, label: n }))
const GRAPH_RANGE = { x: [-2.4, 2.4] as [number, number], y: [-1.6, 2.6] as [number, number] }
const EDGE_CURVE = {
  x: EDGES.flatMap(([a, b]) => [LAYOUT[a][0], LAYOUT[b][0], Number.NaN]),
  y: EDGES.flatMap(([a, b]) => [LAYOUT[a][1], LAYOUT[b][1], Number.NaN]),
}
const ATTENTION_HANDLE = chain(onGrid(0.05), inBox([-2, 2], [-2, 2]))
/** Panels 280 px high at a half-page width. */
const ASPECT = 352 / 280

/** The attention weight alpha_ij on every message edge j -> i (self-loops included), GAT or GATv2. */
function attentionEdges(variant: Variant, a: [number, number]) {
  const r =
    variant === 'gat'
      ? gatConv(FEATURES, EDGE_INDEX, { weight: IDENTITY, attSrc: [a], attDst: [a] })
      : gatConv(FEATURES, EDGE_INDEX, { weight: IDENTITY, att: [a] }, { variant: 'v2' })
  const [source, destination] = toArray(r.edgeIndex) as number[][]
  return { alpha: toFlat(r.attention), source, destination }
}

/** GAT against GATv2 on one small graph: attention into a chosen node, and whether rankings depend on the query. */
export function AttentionOnGraph() {
  const { values: state, set } = useParams({ variant: 'gat' as Variant, query: 3, ax: 1, ay: -1 })
  const t = useTokens()

  const result = useMemo(() => {
    const r = attentionEdges(state.variant, [state.ax, state.ay])
    // weights[i] maps each node j in the closed neighbourhood of i to alpha_ij.
    const weights = NAMES.map(() => new Map<number, number>())
    r.source.forEach((j, k) => weights[r.destination[k]].set(j, r.alpha[k]))
    // Pairs of nodes that two queries rank in opposite orders: always 0 for static attention.
    let flips = 0
    for (let j1 = 0; j1 < NAMES.length; j1++)
      for (let j2 = j1 + 1; j2 < NAMES.length; j2++) {
        let above = false
        let below = false
        for (const m of weights)
          if (m.has(j1) && m.has(j2)) {
            const d = m.get(j1)! - m.get(j2)!
            if (d > 1e-9) above = true
            if (d < -1e-9) below = true
          }
        if (above && below) flips++
      }
    const rankings = weights.map(
      (m, i) =>
        `${NAMES[i]}: ${[...m.entries()]
          .sort((p, q) => q[1] - p[1])
          .map(([j]) => NAMES[j])
          .join(' > ')}`,
    )
    return { weights, flips, rankings }
  }, [state.ax, state.ay, state.variant])

  const i = state.query
  const into = result.weights[i]

  const buildGraph = useCallback(
    (fig: Figure) => {
      const arrows: Arrow[] = [...into.entries()]
        .filter(([j]) => j !== i)
        .map(([j, alpha]): Arrow => {
          const [x0, y0] = LAYOUT[j]
          const [x1, y1] = LAYOUT[i]
          const cut = 0.2 / Math.hypot(x1 - x0, y1 - y0)
          return {
            from: [x0 + (x1 - x0) * cut, y0 + (y1 - y0) * cut],
            to: [x1 - (x1 - x0) * cut, y1 - (y1 - y0) * cut],
            label: formatNumber(alpha),
            width: 1 + 6 * alpha,
            colour: t.tab1,
          }
        })
      const others = NAMES.map((_, j) => j).filter((j) => j !== i)
      return bareChart(
        fig,
        [
          lines([{ name: 'edges', ...EDGE_CURVE, colour: t.muted, width: 1.5 }]),
          points([
            {
              name: 'nodes',
              x: others.map((j) => LAYOUT[j][0]),
              y: others.map((j) => LAYOUT[j][1]),
              labels: others.map((j) => NAMES[j]),
              labelColour: t.fg,
              colour: t.muted,
              size: 16,
            },
            {
              name: 'query',
              x: [LAYOUT[i][0]],
              y: [LAYOUT[i][1]],
              labels: [NAMES[i]],
              labelColour: t.fg,
              colour: t.fg,
              size: 18,
            },
          ]),
          ...arrowLayers(arrows, t.fg),
        ],
        GRAPH_RANGE,
        { title: `attention into ${NAMES[i]}` },
      )
    },
    [into, i, t],
  )
  const buildFeatures = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'features $z_j$',
              x: FEATURES.map((p) => p[0]),
              y: FEATURES.map((p) => p[1]),
              labels: NAMES,
              labelColour: t.fg,
              colour: t.tab0,
            },
            { name: 'query feature', x: [FEATURES[i][0]], y: [FEATURES[i][1]], colour: t.fg, size: 12 },
          ]),
          ...arrowLayers([{ from: [0, 0], to: [state.ax, state.ay], colour: t.fg, label: 'a' }], t.fg),
        ],
        {
          figure: fig,
          title: 'features and attention vector',
          aspect: 'equal',
          x: { label: 'feature 1', limits: [-2.2, 2.2] },
          y: { label: 'feature 2', limits: [-2.2, 2.2] },
        },
      ),
    [i, state.ax, state.ay, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Graph attention: static against dynamic"
      controls={
        <>
          <Select label="score" value={state.variant} options={VARIANTS} onChange={(v) => set({ variant: v })} />
          <Select label="query node $i$" value={state.query} options={QUERIES} onChange={(q) => set({ query: q })} />
        </>
      }
      caption={`Left: a graph of six nodes; the arrows show the attention weights $\\alpha_{ij}$ into the query node ${NAMES[i]} from its neighbours (its weight on itself is a readout), thicker for larger weights. Right: the node features $z_j$, with $W$ the identity, and the attention vector $a$, whose tip can be dragged. With GAT the score is $\\mathrm{LeakyReLU}(a^\\top z_i + a^\\top z_j)$, so every query ranks its neighbours by $a^\\top z_j$, the projection onto $a$: rankings never contradict each other and the count of key pairs ranked oppositely stays 0 wherever $a$ is dragged. With GATv2 the nonlinearity sits inside, $a^\\top \\mathrm{LeakyReLU}(z_i + z_j)$, and the ranking of the same two keys can differ between queries (open the rankings readout).`}
      readouts={[
        { label: `$\\alpha$ of ${NAMES[i]} on itself`, value: formatNumber(into.get(i) ?? 0) },
        { label: 'key pairs ranked oppositely by two queries', value: String(result.flips) },
        { label: 'ranking of each closed neighbourhood', value: result.rankings.join('; ') },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildGraph} />
        <ResponsiveChart
          className="min-w-0"
          aspect={ASPECT}
          build={buildFeatures}
          overlay={
            <DraggablePoints
              points={[[state.ax, state.ay]]}
              constrain={ATTENTION_HANDLE}
              colour={t.tab2}
              labels={['a']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ ax: p[0], ay: p[1] })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
