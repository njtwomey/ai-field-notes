import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { digraph, inDegree, type Graph } from 'omai-engine/graph'
import { messagePassing } from 'omai-engine/nn'
import { rgcnConv } from 'omai-engine/nn/blocks'
import { add, div, matmul, maximum, tensor, toArray, type Value } from 'omai-engine/tensor'
import { type Arrow, arrowLayers, segmentsCurve, slotColour } from '../../_shared/graph-drawing'
import {
  AUTHORS,
  FEATURES,
  N,
  NAMES,
  PAPERS,
  paper,
  POSITIONS,
  RELATION_GRAPHS,
  RELATION_NAMES,
  RELATION_WEIGHTS,
  SELF_WEIGHT,
} from './bibliography'

/** How a relation's messages into a node are normalised: by its own neighbour count, or by the node's total. */
type RgcnNormalisation = 'relation' | 'node'

const H = tensor(FEATURES)
const W0 = tensor(SELF_WEIGHT)
const rows = (v: Value) => toArray(v) as number[][]
const fmt = (p: number[]) => `(${p.map((x) => formatNumber(Number(x.toFixed(3)))).join(', ')})`

/** A graph's edges as an edge index [2, E] (row 0 the sources, row 1 the targets). */
const edgeIndex = (g: Graph) => [g.edges.map((e) => e.source), g.edges.map((e) => e.target)]

/** The union of the relations as one homogeneous graph, for the single-weight comparison. */
const UNION = edgeIndex(
  digraph(
    RELATION_GRAPHS.flatMap((g) => g.edges.map((e) => [e.source, e.target] as const)),
    { nodes: N },
  ),
)
// Single shared weight I: h_i + mean over all neighbours.
const HOMOGENEOUS = rows(add(H, messagePassing(H, UNION, { aggregate: 'mean' })))
const SELF_TERM = rows(matmul(H, W0))

/**
 * One R-GCN term per relation, (1/c) Σ_{j ∈ N_i^r} W_r h_j: with `relation` normalisation c = |N_i^r| (omai's
 * `rgcnConv` with mean aggregation), with `node` normalisation c = Σ_r |N_i^r| over the given relations (the summed
 * messages of `rgcnConv` divided by the in-degree of their union).
 */
function rgcnTerms(relations: { graph: Graph; weight: number[][] }[], normalisation: RgcnNormalisation): Value[] {
  const term = (r: { graph: Graph; weight: number[][] }, aggregate: 'mean' | 'sum') =>
    rgcnConv(H, edgeIndex(r.graph), new Array<number>(r.graph.edges.length).fill(0), {
      weight: [r.weight],
      aggregate,
    })
  if (normalisation === 'relation') return relations.map((r) => term(r, 'mean'))
  const union = digraph(
    relations.flatMap((r) => r.graph.edges.map((e) => [e.source, e.target] as const)),
    { nodes: N },
  )
  const count = maximum(tensor(inDegree(union).map((d) => [d])), 1)
  return relations.map((r) => div(term(r, 'sum'), count))
}

const nearestPaper = ([x, y]: readonly [number, number]) => {
  let best = 1
  let bestD = Infinity
  for (let p = 1; p <= PAPERS; p++) {
    const [px, py] = POSITIONS[paper(p)]
    const d = (px - x) ** 2 + (py - y) ** 2
    if (d < bestD) ((best = p), (bestD = d))
  }
  return best
}

const NORMALISATIONS: { value: RgcnNormalisation; label: string }[] = [
  { value: 'relation', label: 'per relation, $1/|N_i^r|$' },
  { value: 'node', label: 'across relations, $1/\\sum_r |N_i^r|$' },
]
const TYPES = [
  { name: 'author', symbol: 'circle', nodes: Array.from({ length: AUTHORS }, (_, k) => k) },
  { name: 'paper', symbol: 'rect', nodes: Array.from({ length: PAPERS }, (_, k) => AUTHORS + k) },
  {
    name: 'venue',
    symbol: 'triangle',
    nodes: Array.from({ length: N - AUTHORS - PAPERS }, (_, k) => AUTHORS + PAPERS + k),
  },
]
/** Panels 300 px high at a half-page width. */
const ASPECT = 352 / 300

/**
 * One relational graph convolution (`rgcnTerms`) into a chosen paper of a small bibliographic graph: the self term
 * and one term per relation, added tip to tail, against a single shared weight over all neighbours.
 */
export function RelationalMessages() {
  const { values: state, set } = useParams({
    target: 1,
    normalisation: 'relation' as RgcnNormalisation,
    writtenBy: true as boolean,
    cites: true as boolean,
    publishedIn: true as boolean,
  })
  const { target, normalisation } = state
  const t = useTokens()
  const { writtenBy, cites, publishedIn } = state
  const i = paper(target)

  const model = useMemo(() => {
    const active = [writtenBy, cites, publishedIn]
    // One term per relation (zero rows for the switched-off ones are not drawn): three sparse products on 20 nodes.
    const relations = RELATION_GRAPHS.map((graph, r) => ({ graph, weight: RELATION_WEIGHTS[r] })).filter(
      (_, r) => active[r],
    )
    const computed = rgcnTerms(relations, normalisation).map((term) => rows(term))
    let k = 0
    const terms = active.map((on) => (on ? computed[k++] : null))
    // Tip-to-tail: the self term, then each active relation's term.
    const vectors: Arrow[] = []
    let at: [number, number] = [0, 0]
    const push = (d: number[], colour: string, label: string) => {
      const to: [number, number] = [at[0] + d[0], at[1] + d[1]]
      vectors.push({ from: at, to, colour, label, width: 2 })
      at = to
    }
    push(SELF_TERM[i], t.fg, 'self')
    terms.forEach((term, r) => {
      if (term && (term[i][0] !== 0 || term[i][1] !== 0)) push(term[i], slotColour(t, r), RELATION_NAMES[r])
    })
    return { active, terms, vectors, pre: at, out: at.map((x) => Math.max(0, x)) }
  }, [i, normalisation, writtenBy, cites, publishedIn, t])
  const { active, terms, vectors, pre, out } = model

  const buildGraph = useCallback(
    (fig: Figure) => {
      // The graph panel: edges by relation, the target's incoming edges highlighted.
      const edgeSegments = (r: number, into: boolean) =>
        RELATION_GRAPHS[r].edges
          .filter((e) => (e.target === i) === into)
          .map((e) => ({ from: POSITIONS[e.source], to: POSITIONS[e.target] }))
      const curves: Curve[] = []
      RELATION_NAMES.forEach((name, r) => {
        const other = edgeSegments(r, false)
        if (other.length > 0)
          curves.push({ name, ...segmentsCurve(other), colour: slotColour(t, r), width: 1, dash: 'dashed' })
      })
      RELATION_NAMES.forEach((name, r) => {
        const incoming = edgeSegments(r, true)
        if (active[r] && incoming.length > 0)
          curves.push({ name, ...segmentsCurve(incoming), colour: slotColour(t, r), width: 3 })
      })
      return cartesian(
        [
          lines(curves),
          points(
            TYPES.map((type) => ({
              name: type.name,
              x: type.nodes.map((v) => POSITIONS[v][0]),
              y: type.nodes.map((v) => POSITIONS[v][1]),
              labels: type.nodes.map((v) => NAMES[v]),
              labelColour: t.fg,
              colour: t.fg,
              symbol: type.symbol,
              size: 12,
            })),
          ),
        ],
        {
          figure: fig,
          title: `receiving: P${target}`,
          x: { show: false, splitLine: false, limits: [-0.7, 5.7] },
          y: { show: false, splitLine: false, limits: [-0.6, 7.6] },
        },
      )
    },
    [i, target, active, t],
  )
  const buildVectors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...arrowLayers(vectors, t.fg),
          points([
            { name: 'R-GCN', x: [pre[0]], y: [pre[1]], colour: t.fg, size: 10 },
            { name: 'one shared weight', x: [HOMOGENEOUS[i][0]], y: [HOMOGENEOUS[i][1]], colour: t.muted, size: 10 },
          ]),
        ],
        {
          figure: fig,
          title: 'pre-activation vector, tip to tail',
          aspect: 'equal',
          x: { label: 'feature 1', limits: [-0.5, 6] },
          y: { label: 'feature 2', limits: [-1, 4.5] },
        },
      ),
    [vectors, pre, i, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Relational messages into one paper"
      controls={
        <>
          <NumberField
            label="target paper"
            value={target}
            onChange={(v) => set({ target: v })}
            min={1}
            max={PAPERS}
            step={1}
            integer
          />
          <Select
            label="normalisation"
            value={normalisation}
            options={NORMALISATIONS}
            onChange={(v) => set({ normalisation: v })}
          />
          <Toggle label="written by" value={state.writtenBy} onChange={(v) => set({ writtenBy: v })} />
          <Toggle label="cites" value={state.cites} onChange={(v) => set({ cites: v })} />
          <Toggle label="published in" value={state.publishedIn} onChange={(v) => set({ publishedIn: v })} />
        </>
      }
      caption={`Left: a bibliographic graph of 8 authors (circles), 8 papers (squares) and 4 venues (triangles), with three relations into papers: written by (author to paper), cites (cited paper to citing paper) and published in (venue to paper). Drag the amber marker to choose the paper that receives; its incoming edges are drawn solid. Right: the paper's new vector before the ReLU, built tip to tail from the self term $W_0 h$ and one term per relation, $(1/c) \\sum W_r h_j$ over that relation's neighbours. The weights are the worked example's: written by swaps the two features, cites halves them, published in keeps the first. The grey point is a homogeneous layer with one shared weight (the identity) averaging all neighbours together. Switching a relation off removes its arrow; with normalisation per relation, every relation weighs the same however many neighbours it has, while normalising across relations lets the relation with most neighbours dominate.`}
      readouts={[
        ...terms.map((term, r) => ({ label: `${RELATION_NAMES[r]} term`, value: term ? fmt(term[i]) : 'off' })),
        { label: 'R-GCN output after ReLU', value: fmt(out) },
        { label: 'one shared weight', value: fmt(HOMOGENEOUS[i]) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={ASPECT}
          build={buildGraph}
          overlay={
            <DraggablePoints
              points={[POSITIONS[i]]}
              colour={t.tab3}
              labels={[`P${target}`]}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ target: nearestPaper(p) })
              }}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildVectors} />
      </div>
    </FigureFrame>
  )
}
