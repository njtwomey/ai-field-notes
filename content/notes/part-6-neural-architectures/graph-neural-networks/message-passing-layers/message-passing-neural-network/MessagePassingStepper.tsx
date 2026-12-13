import { useCallback, useMemo } from 'react'
import { lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bfs, graph } from 'omai-engine/graph'
import { messagePassing } from 'omai-engine/nn'
import { add, toFlat } from 'omai-engine/tensor'
import { type Arrow, arrowLayers, bareChart, colouredNodes, sequentialColour } from '../../_shared/graph-drawing'

// The worked example's graph: a triangle 1-2-3 with a tail 3-4 (nodes 0-3 here), and a bond order per edge.
const N = 4
const EDGES: [number, number, number][] = [
  [0, 1, 1],
  [0, 2, 2],
  [1, 2, 1],
  [2, 3, 2],
]
const POS: [number, number][] = [
  [0, 1],
  [0, -1],
  [1.6, 0],
  [3.2, 0],
]
const H0 = [1, 2, 3, 4]
const ROUNDS = 3
const AGGREGATORS = ['sum', 'mean', 'max'] as const
type Aggregator = (typeof AGGREGATORS)[number]

const GRAPH = graph(
  EDGES.map(([a, b]) => [a, b] as const),
  { nodes: N },
)
// The undirected edges as an edge index [2, E], each edge listed once each way, with its bond order.
const EDGE_INDEX = [
  [...EDGES.map(([a]) => a), ...EDGES.map(([, b]) => b)],
  [...EDGES.map(([, b]) => b), ...EDGES.map(([a]) => a)],
]
const BOND_ORDER = [...EDGES.map(([, , w]) => w), ...EDGES.map(([, , w]) => w)]

const neighbours = (v: number) => EDGES.flatMap(([a, b, w]) => (a === v ? [{ u: b, w }] : b === v ? [{ u: a, w }] : []))

/** Hop distance from v to every node (breadth-first search). */
const hops = (v: number): number[] => Array.from(bfs(GRAPH, v).distance)

const AGGREGATOR_OPTIONS = AGGREGATORS.map((a) => ({ value: a, label: a }))
const NODE_OPTIONS = [1, 2, 3, 4].map((v) => ({ value: v, label: String(v) }))
const STEPS = 2 * ROUNDS + 1
const RANGE = { x: [-0.6, 3.8] as [number, number], y: [-1.5, 1.5] as [number, number] }
const stamp = (s: number) => (s === 0 ? 'start' : `round ${Math.ceil(s / 2)}: ${s % 2 === 1 ? 'messages' : 'update'}`)

/** Message passing on a four-node graph, one phase at a time: messages along the edges, then the update. */
export function MessagePassingStepper() {
  const { values: state, set } = useParams({ aggregate: 'sum' as Aggregator, node: 3, weighted: false as boolean })
  const t = useTokens()
  const pb = usePlayback(STEPS, { fps: 60 })
  const step = Math.min(pb.frame, STEPS - 1)

  // The whole trace up front: h^(t) for t = 0..ROUNDS, and the sum, mean and max received by every node per round.
  // Message M(h_v, h_w, w_vw) = w_vw h_w (the source feature, weighted by the bond order when edge features are on);
  // update U(h_v, m_v) = h_v + m_v.
  const trace = useMemo(() => {
    const weights = state.weighted ? { edgeWeight: BOND_ORDER } : {}
    const h: number[][] = [H0]
    const received: Record<Aggregator, number[]>[] = []
    for (let r = 0; r < ROUNDS; r++) {
      const prev = h[r].map((v) => [v])
      const messages = (aggregate: Aggregator) => messagePassing(prev, EDGE_INDEX, { aggregate, ...weights })
      received.push(
        Object.fromEntries(AGGREGATORS.map((a) => [a, toFlat(messages(a))])) as Record<Aggregator, number[]>,
      )
      h.push(toFlat(add(prev, messages(state.aggregate))))
    }
    return { h, received }
  }, [state.aggregate, state.weighted])

  const v = state.node - 1
  const round = Math.ceil(step / 2) // the round being shown (0 at the start)
  const sending = step % 2 === 1 // odd steps: messages of round `round`, computed from h^(round-1)
  const shown = trace.h[sending ? round - 1 : round]
  const reached = sending ? round - 1 : round // rounds completed
  const dist = useMemo(() => hops(v), [v])

  const build = useCallback(
    (fig: Figure) => {
      const [lo, hi] = [Math.min(...shown), Math.max(...shown)]
      const colours = shown.map((x) => sequentialColour(hi > lo ? (x - lo) / (hi - lo) : 0.5))
      const arrows: Arrow[] = sending
        ? neighbours(v).map(({ u, w }): Arrow => {
            const [x0, y0] = POS[u]
            const [x1, y1] = POS[v]
            const len = Math.hypot(x1 - x0, y1 - y0)
            const cut = 0.22 / len // stop short of both nodes
            const m = (state.weighted ? w : 1) * trace.h[round - 1][u]
            return {
              from: [x0 + (x1 - x0) * cut, y0 + (y1 - y0) * cut],
              to: [x1 - (x1 - x0) * cut, y1 - (y1 - y0) * cut],
              label: formatNumber(m),
              colour: t.tab1,
              width: 2,
            }
          })
        : []
      const field = POS.filter((_, i) => dist[i] <= reached)
      const ring: PointSet[] =
        field.length > 0
          ? [
              {
                name: `reached node ${state.node}`,
                x: field.map((p) => p[0]),
                y: field.map((p) => p[1]),
                colour: t.fg,
                size: 34,
              },
            ]
          : []
      return bareChart(
        fig,
        [
          lines([
            {
              name: 'edges',
              x: EDGES.flatMap(([a, b]) => [POS[a][0], POS[b][0], Number.NaN]),
              y: EDGES.flatMap(([a, b]) => [POS[a][1], POS[b][1], Number.NaN]),
              colour: t.muted,
              width: state.weighted ? 2 : 1.5,
            },
          ]),
          points([
            ...ring,
            ...colouredNodes(POS, colours, {
              name: 'node value',
              size: 26,
              labels: shown.map((x, i) => `${i + 1}: ${formatNumber(x)}`),
              labelColour: t.fg,
            }),
          ]),
          ...arrowLayers(arrows, t.fg),
        ],
        RANGE,
      )
    },
    [shown, sending, v, state.weighted, state.node, trace, round, dist, reached, t],
  )

  const received = round > 0 ? trace.received[round - 1] : null
  const phase =
    step === 0
      ? 'Step 0: the initial features $h^{(0)}$.'
      : sending
        ? `Round ${round}, messages: every neighbour $w$ of node ${state.node} sends $M = ${state.weighted ? 'w_{vw} \\cdot ' : ''}h_w^{(${round - 1})}$.`
        : `Round ${round}, update: every node sets $h_v^{(${round})} = h_v^{(${round - 1})} + m_v^{(${round})}$.`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Message passing, one phase at a time"
      playback={pb}
      controls={
        <>
          <Select
            label="aggregator"
            value={state.aggregate}
            options={AGGREGATOR_OPTIONS}
            onChange={(a) => set({ aggregate: a })}
          />
          <Select label="inspect node" value={state.node} options={NODE_OPTIONS} onChange={(n) => set({ node: n })} />
          <Toggle label="edge features (bond order)" value={state.weighted} onChange={(w) => set({ weighted: w })} />
          <div className="w-full">
            <Player controller={pb} stamp={stamp} />
          </div>
        </>
      }
      caption={`${phase} The graph is the worked example's: a triangle 1–2–3 with a tail 3–4, scalar features $h^{(0)} = (1, 2, 3, 4)$, message $M = h_w$ (times the bond order $w_{vw}$ when edge features are on) and update $h_v + m_v$. Node colour shows the current value; the dark rings mark the nodes whose initial features have reached the inspected node after the rounds completed so far, which grow by one hop per round. The readouts give the sum, mean and max of the messages the inspected node receives in the round shown, whichever aggregator the update uses: sum separates nodes 1 and 2 from the rest by count, mean and max do not count neighbours.`}
      readouts={[
        ...AGGREGATORS.map((a) => ({
          label: `${a} received by node ${state.node}${a === state.aggregate ? ' (used)' : ''}`,
          value: received ? formatNumber(received[a][v]) : '·',
        })),
        { label: `$h$ of node ${state.node}`, value: formatNumber(shown[v]) },
        { label: 'sum readout over nodes', value: formatNumber(shown.reduce((s, x) => s + x, 0)) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart aspect={576 / 300} build={build} />
      </div>
    </FigureFrame>
  )
}
