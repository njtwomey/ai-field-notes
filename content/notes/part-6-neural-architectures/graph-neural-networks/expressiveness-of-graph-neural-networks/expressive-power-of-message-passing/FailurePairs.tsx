import { useCallback, useMemo } from 'react'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { randomWalkPositionalEncoding, triangles, type Graph } from 'omai-engine/graph'
import { GCNConv, ginConv, globalPool, mlp, Tanh } from 'omai-engine/nn'
import { norm } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, sub, tanh, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { drawingRange, graphChart, graphLayers } from '../_shared/graph-layers'
import { messageEdges, pairById, PAIRS, type Drawn } from '../_shared/graph-pairs'
import { refine } from '../_shared/wl-graphs'

const PAIR_OPTIONS = PAIRS.map((p) => ({ value: p.id, label: p.label }))
const FEATURES: { value: Features; label: string }[] = [
  { value: 'none', label: 'none (all equal)' },
  { value: 'triangles', label: 'triangle count' },
  { value: 'random-walk', label: 'random-walk return probabilities' },
  { value: 'random', label: 'random number per node' },
]
type Features = 'none' | 'random' | 'triangles' | 'random-walk'
const LAYERS = 3
const WIDTH = 8

function features(g: Graph, kind: Features, seed: number): number[][] {
  if (kind === 'none') return Array.from({ length: g.n }, () => [1])
  // Triangles through each node: the number of edges among its neighbours.
  if (kind === 'triangles') return Array.from(triangles(g), (t) => [1 + t])
  if (kind === 'random-walk') return toArray(randomWalkPositionalEncoding(g, 6)) as number[][]
  return toFlat(new Generator(keyFromPath(0, seed)).uniform([g.n])).map((u) => [u])
}

/** Sum readout of each layer's node vectors, concatenated over the layers, for a GIN and a GCN with fixed weights. */
function readouts(d: Drawn, x: number[][]) {
  const dim = x[0].length
  const edgeIndex = messageEdges(d.edges)
  const s = new Generator(11)
  const gin = Array.from({ length: LAYERS }, (_, l) => {
    const net = mlp([l === 0 ? dim : WIDTH, 16, WIDTH], { activation: () => new Tanh(), key: s.nextKey() })
    return (z: Value) => tanh(net.forward(z))
  })
  const gcn = Array.from({ length: LAYERS }, (_, l) => {
    const layer = new GCNConv(l === 0 ? dim : WIDTH, WIDTH, { key: s.nextKey() })
    return (z: Value) => tanh(layer.forward({ x: z, edgeIndex }))
  })
  const sum = (h: Value) => toFlat(globalPool(h, undefined, 'sum'))
  const run = (step: (l: number, h: Value) => Value) => {
    let h: Value = tensor(x)
    const out = [...sum(h)]
    for (let l = 0; l < LAYERS; l++) {
      h = step(l, h)
      out.push(...sum(h))
    }
    return out
  }
  return {
    gin: run((l, h) => ginConv(h, edgeIndex, gin[l])),
    gcn: run((l, h) => gcn[l](h)),
  }
}

const distance = (a: number[], b: number[]) => {
  const d = item(norm(sub(a, b)))
  return d < 1e-9 ? 0 : d
}

/** 1-WL failure pairs, and what node features do to them. */
export function FailurePairs() {
  const { values, set } = useParams({ pair: 'hexagon-triangles', features: 'none' as Features, seed: 1 })
  const pair = pairById(values.pair)
  const t = useTokens()
  const r = useMemo(() => {
    const xl = features(pair.left.graph, values.features, values.seed)
    const xr = features(pair.right.graph, values.features, values.seed + 5000)
    // Discrete labels for colour refinement: equal feature vectors (to 1e-9) share a label in both graphs.
    const key = (row: number[]) => row.map((v) => v.toPrecision(9)).join(',')
    const distinct = [...new Set([...xl, ...xr].map(key))].sort()
    const label = (rows: number[][]) => rows.map((row) => distinct.indexOf(key(row)))
    const wl = refine([pair.left.graph, pair.right.graph], [label(xl), label(xr)])
    const left = readouts(pair.left, xl)
    const right = readouts(pair.right, xr)
    // The same graph again with a second draw of its features: zero unless the features are random.
    const again = readouts(pair.left, features(pair.left.graph, values.features, values.seed + 9999))
    return { wl, left, right, again }
  }, [pair, values.features, values.seed])
  const last = r.wl.colours[r.wl.colours.length - 1]
  const classes = r.wl.classes[r.wl.classes.length - 1]
  const shown = classes <= 8
  const range = useMemo(() => drawingRange([pair.left, pair.right]), [pair])
  const panel = useCallback(
    (k: 0 | 1) => (fig: Figure) => {
      const d = k === 0 ? pair.left : pair.right
      const names = Array.from({ length: classes }, (_, c) => `colour ${c + 1}`)
      const layers = graphLayers(d, t, {
        classes: shown ? last[k] : undefined,
        classNames: names,
        labels: shown ? last[k].map((c) => String(c + 1)) : undefined,
      })
      return graphChart(fig, layers, range, d.name)
    },
    [pair, last, classes, shown, t, range],
  )
  const buildLeft = useMemo(() => panel(0), [panel])
  const buildRight = useMemo(() => panel(1), [panel])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Graph pairs that message passing cannot separate"
      controls={
        <>
          <Select
            label="pair of graphs"
            value={values.pair}
            options={PAIR_OPTIONS}
            onChange={(v) => set({ pair: v })}
          />
          <Select
            label="added node feature"
            value={values.features}
            options={FEATURES}
            onChange={(v) => set({ features: v })}
          />
          {values.features === 'random' && (
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={9999}
              step={1}
              integer
            />
          )}
        </>
      }
      readouts={[
        { label: 'colour refinement: stable colours', value: String(classes) },
        {
          label: 'colour refinement: verdict',
          value: r.wl.distinguishedAt >= 0 ? `separated at round ${r.wl.distinguishedAt}` : 'tied',
        },
        { label: 'GIN: distance between the graphs', value: formatNumber(distance(r.left.gin, r.right.gin)) },
        { label: 'GCN: distance between the graphs', value: formatNumber(distance(r.left.gcn, r.right.gcn)) },
        {
          label: `GIN: ${pair.left.name}, two feature draws`,
          value: formatNumber(distance(r.left.gin, r.again.gin)),
        },
      ]}
      caption={`${pair.note} Nodes are coloured by their stable colour-refinement colour, started from the chosen feature (all nodes alike when none is added; with random numbers every node is its own colour and the colours are not drawn). The readouts sum each layer's node vectors of a GIN and a GCN with the same fixed random weights for both graphs (3 layers): a distance of 0 means the network gives the two graphs identical outputs. Triangle counts separate the 6-cycle from two triangles; return probabilities also separate decalin from bicyclopentyl; neither separates the two strongly regular graphs. Random features separate everything, but the last readout shows that they also separate a graph from itself.`}
    >
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildLeft} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildRight} />
      </div>
    </FigureFrame>
  )
}
