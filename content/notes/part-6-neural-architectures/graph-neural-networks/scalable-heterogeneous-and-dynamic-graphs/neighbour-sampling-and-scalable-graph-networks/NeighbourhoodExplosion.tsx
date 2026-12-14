import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { barabasiAlbertGraph, bfs, neighbourSample, type Graph, type NeighbourSample } from 'omai-engine/graph'
import { messagePassing } from 'omai-engine/nn'
import { keyFromPath, normal } from 'omai-engine/random'
import { add, item, mul, norm, sub, take, type Value } from 'omai-engine/tensor'

const N = 2000
const FANOUTS = [1, 2, 3, 4, 6, 8, 10, 12, 15, 20]
const DRAWS = 2

/** Relative error of the sampled output at the targets against the exact one, |a - e| / |e| over the targets. */
function relativeError(approx: Value, exact: Value, targets: readonly number[]): number {
  const e = take(exact, targets, 0)
  const den = item(norm(e))
  return den > 0 ? item(norm(sub(take(approx, targets, 0), e))) / den : 0
}

/** Nodes needed down to each depth k = 0..L with full neighbourhoods: everything within k hops of a target. */
function touchedFull(g: Graph, targets: readonly number[], layers: number): number[] {
  const distance = Array.from(bfs(g, targets, { maxDepth: layers }).distance)
  return Array.from({ length: layers + 1 }, (_, k) => distance.filter((d) => d >= 0 && d <= k).length)
}

/** Every undirected edge of the graph as an edge index [2, E], listed once each way. */
function bothWays(g: Graph): [number[], number[]] {
  const source = g.edges.map((e) => e.source)
  const target = g.edges.map((e) => e.target)
  return [
    [...source, ...target],
    [...target, ...source],
  ]
}

/**
 * L rounds of the weight-free layer h_v <- (h_v + mean_{u -> v} h_u) / 2. Without a sample every round uses the whole
 * graph; with one, the round that produces depth-k vectors averages over the neighbours drawn at hop k (GraphSAGE:
 * the last round, which gives the targets' outputs, uses the targets' own sampled neighbours).
 */
function meanRounds(edges: [number[], number[]], h: Value, layers: number, sample?: NeighbourSample): Value {
  let out = h
  for (let r = 0; r < layers; r++) {
    const hop = sample?.hops[layers - 1 - r]
    const index = hop ? [hop.src, hop.dst] : edges
    out = mul(add(out, messagePassing(out, index, { aggregate: 'mean', numNodes: N })), 0.5)
  }
  return out
}

/** Panels 260 px high at a half-page width. */
const ASPECT = 352 / 260

/**
 * Nodes an L-layer minibatch needs on a Barabási–Albert graph, with full neighbourhoods (hop distances by
 * breadth-first search) and with GraphSAGE sampling (`neighbourSample`), and the error that sampling adds to a fixed
 * mean-aggregation network.
 */
export function NeighbourhoodExplosion() {
  const { values: state, set } = useParams({ edgesPerNode: 3, batch: 16, layers: 3, fanout: 5, seed: 1 })
  const { edgesPerNode, batch, layers, fanout, seed } = state
  const t = useTokens()

  const graph = useMemo(() => barabasiAlbertGraph(keyFromPath(0, seed, 'graph'), N, edgesPerNode), [seed, edgesPerNode])
  const edges = useMemo(() => bothWays(graph), [graph])
  const features = useMemo(() => normal(keyFromPath(0, seed, 'features'), [N, 1]), [seed])
  // The targets: b nodes spread over the graph by a fixed stride (late, low-degree nodes as well as early hubs).
  const targets = useMemo(() => Array.from({ length: batch }, (_, i) => (i * 1237 + 11) % N), [batch])

  const full = useMemo(() => ({ touched: touchedFull(graph, targets, layers) }), [graph, targets, layers])
  const sampled = useMemo(() => {
    const s = neighbourSample(graph, targets, new Array(layers).fill(fanout), keyFromPath(0, seed, 'sample'))
    return { sample: s, touched: s.layers.map((l) => l.length) }
  }, [graph, targets, layers, fanout, seed])

  // The sweep over fan-outs: nodes needed at depth L (as a fraction of the full computation graph) and the relative
  // error at the targets, each averaged over DRAWS samples.
  const sweep = useMemo(() => {
    const exact = meanRounds(edges, features, layers)
    const fraction: number[] = []
    const error: number[] = []
    for (const S of FANOUTS) {
      let f = 0
      let e = 0
      for (let d = 0; d < DRAWS; d++) {
        const run = neighbourSample(graph, targets, new Array(layers).fill(S), keyFromPath(0, seed, 'sweep', d))
        f += run.layers[layers].length / full.touched[layers]
        e += relativeError(meanRounds(edges, features, layers, run), exact, targets)
      }
      fraction.push(f / DRAWS)
      error.push(e / DRAWS)
    }
    return { fraction, error }
  }, [graph, edges, features, targets, layers, seed, full])

  const exactNow = useMemo(() => meanRounds(edges, features, layers), [edges, features, layers])
  const errorNow = relativeError(meanRounds(edges, features, layers, sampled.sample), exactNow, targets)

  const depths = useMemo(() => Array.from({ length: layers + 1 }, (_, k) => k), [layers])
  const bound = useMemo(
    () => depths.map((k) => Math.min(N, batch * depths.slice(0, k + 1).reduce((s, j) => s + fanout ** j, 0))),
    [depths, batch, fanout],
  )

  const setFanout = (x: number) => set({ fanout: Math.max(1, Math.min(20, Math.round(x))) })
  const tradeOffTop = fitRange([0, ...sweep.fraction, ...sweep.error, errorNow])[1]

  const buildDepth = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'full neighbourhood', x: depths, y: full.touched, colour: t.fg, markers: true },
            { name: `sampled, $S$ = ${fanout}`, x: depths, y: sampled.touched, colour: t.tab0, markers: true },
            { name: 'bound', x: depths, y: bound, colour: t.muted, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'nodes needed by depth',
          x: { label: 'depth $k$ (hops from the targets)', limits: [0, layers], ticks: { interval: 1 } },
          y: { label: 'nodes needed', scale: 'log', limits: [1, N * 1.5] },
        },
      ),
    [depths, full, sampled, bound, fanout, layers, t],
  )
  const buildTradeOff = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'sampled / full nodes', x: FANOUTS, y: sweep.fraction, colour: t.tab0, markers: true },
            { name: 'relative error', x: FANOUTS, y: sweep.error, colour: t.tab1, markers: true },
          ]),
          points([
            {
              name: 'current $S$',
              x: [fanout, fanout],
              y: [sampled.touched[layers] / full.touched[layers], errorNow],
              colour: t.fg,
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          title: `trade-off at $L$ = ${layers}`,
          x: { label: 'fan-out $S$', limits: [0, 21] },
          y: { label: 'fraction / relative error', limits: [0, tradeOffTop] },
        },
      ),
    [sweep, fanout, sampled, full, layers, errorNow, tradeOffTop, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Neighbourhood explosion and neighbour sampling"
      controls={
        <>
          <NumberField
            label="edges per new node $m$"
            value={edgesPerNode}
            onChange={(v) => set({ edgesPerNode: v })}
            min={1}
            max={8}
            step={1}
            integer
            ladder={[1, 2, 3, 5, 8]}
          />
          <NumberField
            label="targets per minibatch $b$"
            value={batch}
            onChange={(v) => set({ batch: v })}
            min={1}
            max={512}
            step={1}
            integer
            ladder={[1, 16, 64, 256]}
          />
          <NumberField
            label="layers $L$"
            value={layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="fan-out $S$ per layer"
            value={fanout}
            onChange={(v) => set({ fanout: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[2, 5, 10, 15]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      caption={`A Barabási–Albert graph of ${N} nodes, each new node attached to $m$ earlier ones, so a few early nodes become hubs with over a hundred neighbours. Left: the number of distinct nodes whose vectors an $L$-layer network needs to compute the outputs of $b$ targets, by depth, with full neighbourhoods (ink) and with a sample of at most $S$ neighbours per node and layer (coloured); the dashed line is the bound $b(1 + S + \\dots + S^k)$, and the top of the axis is the whole graph. Right: as $S$ varies, the sampled computation graph as a fraction of the full one, and the relative error that sampling adds to the targets' outputs of a fixed network whose layer averages each node with the mean of its neighbours. Drag the vertical line to set $S$. Two or three full layers already reach most of the graph; a fan-out of 5 to 10 keeps a fraction of it and adds an error of about 10 per cent at three layers.`}
      readouts={[
        { label: `full: nodes needed at depth ${layers}`, value: `${full.touched[layers]} of ${N}` },
        { label: `sampled, $S$ = ${fanout}`, value: `${sampled.touched[layers]}` },
        { label: 'bound $b(1 + S + \\dots + S^L)$', value: formatNumber(bound[layers]) },
        { label: 'relative error at the targets', value: formatNumber(Number(errorNow.toPrecision(2))) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildDepth} />
        <ResponsiveChart
          className="min-w-0"
          aspect={ASPECT}
          build={buildTradeOff}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={fanout}
              onChange={setFanout}
              min={1}
              max={20}
              step={1}
              label="$S$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
