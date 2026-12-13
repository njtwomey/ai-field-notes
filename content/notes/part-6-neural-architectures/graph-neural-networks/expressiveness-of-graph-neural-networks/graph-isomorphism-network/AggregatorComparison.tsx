import { useCallback, useEffect, useMemo } from 'react'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, Player, ResponsiveChart, useParams, usePlayback, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { graph, weisfeilerLehman } from 'omai-engine/graph'
import { ginConv, globalPool, messagePassing, mlp, Tanh } from 'omai-engine/nn'
import { norm } from 'omai-engine/numerics/linalg'
import { Generator } from 'omai-engine/random'
import { add, item, sub, tanh, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { drawingRange, graphChart, graphLayers } from '../_shared/graph-layers'
import { messageEdges, type Drawn } from '../_shared/graph-pairs'

type Side = Drawn & { features: number[]; focus: number }
type Case = { id: string; label: string; left: Side; right: Side; note: string }

function side(name: string, pos: [number, number][], edges: [number, number][], features: number[], focus: number) {
  return { name, graph: graph(edges, { nodes: pos.length }), pos, edges, features, focus }
}

/** A centre at the origin with leaves on a circle, carrying the given features. */
function star(name: string, leaves: number[], centreFeature = 1): Side {
  const k = leaves.length
  const pos: [number, number][] = [[0, 0]]
  for (let i = 0; i < k; i++) {
    const a = Math.PI / 2 + (2 * Math.PI * i) / k
    pos.push([1.2 * Math.cos(a), 1.2 * Math.sin(a)])
  }
  return side(
    name,
    pos,
    leaves.map((_, i) => [0, i + 1]),
    [centreFeature, ...leaves],
    0,
  )
}

const ring = (n: number, cx: number, r: number): [number, number][] =>
  Array.from({ length: n }, (_, i) => [
    cx + r * Math.cos(Math.PI / 2 + (2 * Math.PI * i) / n),
    r * Math.sin(Math.PI / 2 + (2 * Math.PI * i) / n),
  ])

const CASES: Case[] = [
  {
    id: 'path-star',
    label: 'path and star, equal features',
    left: side(
      'path',
      [
        [-1.5, 0],
        [-0.5, 0],
        [0.5, 0],
        [1.5, 0],
      ],
      [
        [0, 1],
        [1, 2],
        [2, 3],
      ],
      [1, 1, 1, 1],
      1,
    ),
    right: star('star', [1, 1, 1]),
    note: 'Every node carries feature 1. The marked nodes have two and three neighbours with identical vectors.',
  },
  {
    id: 'repeat',
    label: 'neighbours {2, 3} and {2, 3, 3}',
    left: star('two leaves', [2, 3]),
    right: star('three leaves', [2, 3, 3]),
    note: 'The marked centres see the same set of neighbour features, once with feature 3 repeated.',
  },
  {
    id: 'proportions',
    label: 'neighbours {2, 3} and {2, 2, 3, 3}',
    left: star('two leaves', [2, 3]),
    right: star('four leaves', [2, 2, 3, 3]),
    note: 'The marked centres see the same proportions of neighbour features, the second with every feature doubled.',
  },
  {
    id: 'hexagon-triangles',
    label: '6-cycle and two triangles',
    left: side(
      '6-cycle',
      ring(6, 0, 1),
      Array.from({ length: 6 }, (_, i) => [i, (i + 1) % 6] as [number, number]),
      [1, 1, 1, 1, 1, 1],
      0,
    ),
    right: side(
      'two triangles',
      [...ring(3, -1.1, 0.8), ...ring(3, 1.1, 0.8)],
      [
        [0, 1],
        [1, 2],
        [2, 0],
        [3, 4],
        [4, 5],
        [5, 3],
      ],
      [1, 1, 1, 1, 1, 1],
      0,
    ),
    note: 'Both graphs are 2-regular with equal features, so 1-WL ties and so does every aggregator.',
  },
]

const LAYERS = 3
const WIDTH = 8
type Aggregate = 'sum' | 'mean' | 'max'

/** Vectors equal to 1e-9 share a key. */
const keyOf = (row: number[]) => row.map((v) => (Math.abs(v) < 1e-12 ? 0 : v).toPrecision(9)).join(',')

/** Fixed random tanh MLPs, one per layer, shared by both graphs (as one trained network would be). */
function mlps(seed: number) {
  const s = new Generator(seed)
  return Array.from({ length: LAYERS }, (_, l) => {
    const net = mlp([l === 0 ? 1 : WIDTH, 16, WIDTH], { activation: () => new Tanh(), key: s.nextKey() })
    return (x: Value) => tanh(net.forward(x))
  })
}

/** One layer: MLP(h_v + the sum, mean or max of the neighbours' h_u), ε = 0; the sum is the GIN layer. */
function layer(h: Value, edgeIndex: number[][], net: (x: Value) => Value, aggregate: Aggregate): Value {
  return aggregate === 'sum' ? ginConv(h, edgeIndex, net) : net(add(h, messagePassing(h, edgeIndex, { aggregate })))
}

/** Node vectors of both graphs after each layer, and their shared equality classes. */
function run(c: Case, aggregate: Aggregate) {
  const nets = mlps(7)
  const hs = [c.left, c.right].map((g) => {
    const edgeIndex = messageEdges(g.edges)
    let h: Value = tensor(g.features.map((f) => [f]))
    const out: Value[] = [h]
    for (let l = 0; l < LAYERS; l++) {
      h = layer(h, edgeIndex, nets[l], aggregate)
      out.push(h)
    }
    return out
  })
  const layers = hs.map((g) => g.map((h) => toArray(h) as number[][]))
  // Classes per layer, numbered by sorted vector keys so that both graphs share the palette.
  const classes = Array.from({ length: LAYERS + 1 }, (_, l) => {
    const keys = layers.map((g) => g[l].map(keyOf))
    const distinct = [...new Set(keys.flat())].sort()
    const index = new Map(distinct.map((k, i) => [k, i]))
    return { ids: keys.map((ks) => ks.map((k) => index.get(k)!)), count: distinct.length }
  })
  // Graph readout up to layer l: the sums of node vectors of layers 0..l, concatenated.
  const pooled = hs.map((g) => g.map((h) => toFlat(globalPool(h, undefined, 'sum'))))
  const readout = (g: number, l: number) => pooled[g].slice(0, l + 1).flat()
  const distance = (l: number) => item(norm(sub(readout(0, l), readout(1, l))))
  return { layers, classes, distance }
}

const CASE_OPTIONS = CASES.map((x) => ({ value: x.id, label: x.label }))
const AGGREGATES: { value: Aggregate; label: string }[] = [
  { value: 'sum', label: 'sum (GIN)' },
  { value: 'mean', label: 'mean' },
  { value: 'max', label: 'max' },
]

/** GIN layers with sum, mean or max aggregation on pairs of graphs, one layer per step. */
export function AggregatorComparison() {
  const { values: state, set } = useParams({ pair: 'path-star', aggregate: 'sum' as Aggregate })
  const t = useTokens()
  const c = CASES.find((x) => x.id === state.pair) ?? CASES[0]
  const result = useMemo(() => run(c, state.aggregate), [c, state.aggregate])
  const all = useMemo(
    () => (['sum', 'mean', 'max'] as const).map((a) => ({ a, r: a === state.aggregate ? result : run(c, a) })),
    [c, state.aggregate, result],
  )
  // Colour refinement of both graphs at once, as one disjoint union, so colours compare across the graphs.
  const wl = useMemo(() => {
    const n = c.left.pos.length
    const union = graph([...c.left.edges, ...c.right.edges.map(([a, b]) => [a + n, b + n] as [number, number])], {
      nodes: n + c.right.pos.length,
    })
    return weisfeilerLehman(union, { nodeLabels: [...c.left.features, ...c.right.features] })
  }, [c])
  const pb = usePlayback(LAYERS + 1, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [c, pause, seek])
  const layer = Math.min(pb.frame, LAYERS)
  const ids = result.classes[layer].ids
  const count = result.classes[layer].count
  const focusEqual = ids[0][c.left.focus] === ids[1][c.right.focus]
  const firstSplit = (r: ReturnType<typeof run>) => {
    const l = r.classes.findIndex((cl) => cl.ids[0][c.left.focus] !== cl.ids[1][c.right.focus])
    return l < 0 ? 'never' : `layer ${l}`
  }
  const wlFocus = wl.history.findIndex((cs) => cs[c.left.focus] !== cs[c.left.pos.length + c.right.focus])

  const range = useMemo(() => drawingRange([c.left, c.right], 0.5), [c])
  const panel = useCallback(
    (k: 0 | 1) => (fig: Figure) => {
      const g = k === 0 ? c.left : c.right
      const layers = graphLayers(g, t, {
        classes: ids[k],
        classNames: Array.from({ length: count }, (_, j) => `vector ${j + 1}`),
        labels: ids[k].map((id, v) => (layer === 0 ? `$x$ = ${g.features[v]}` : String(id + 1))),
        marked: [g.focus],
      })
      return graphChart(fig, layers, range, g.name)
    },
    [c, ids, count, layer, t, range],
  )
  const buildLeft = useMemo(() => panel(0), [panel])
  const buildRight = useMemo(() => panel(1), [panel])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sum, mean and max aggregation in GIN layers"
      playback={pb}
      controls={
        <>
          <Select label="pair" value={state.pair} options={CASE_OPTIONS} onChange={(v) => set({ pair: v })} />
          <Select
            label="aggregator"
            value={state.aggregate}
            options={AGGREGATES}
            onChange={(v) => set({ aggregate: v })}
          />
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `layer ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: `after layer ${layer}: distinct node vectors`, value: String(count) },
        { label: `after layer ${layer}: marked nodes`, value: focusEqual ? 'equal vectors' : 'different vectors' },
        { label: `after layer ${layer}: graph readout distance`, value: formatNumber(result.distance(layer)) },
        ...all.map(({ a, r }) => ({ label: `marked nodes first differ: ${a}`, value: firstSplit(r) })),
        { label: 'marked nodes first differ: 1-WL colours', value: wlFocus < 0 ? 'never' : `round ${wlFocus}` },
      ]}
      caption={`${c.note} Each layer computes MLP($h_v$ + aggregate of the neighbours' $h_u$) with $\\varepsilon = 0$ and fixed random tanh MLPs (width ${WIDTH}), the same weights for both graphs. Nodes with equal vectors share a colour and a number in both panels; the ringed nodes are the ones compared. Step through the layers, and switch the aggregator: sum separates whatever 1-WL separates, mean only multisets with different proportions, max only multisets with different sets of values. The graph readout sums each layer's node vectors and concatenates the layers.`}
    >
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildLeft} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildRight} />
      </div>
    </FigureFrame>
  )
}
