/**
 * A two-hop "replacement model" built by hand, and its attribution graph on one prompt, for the figure of
 * circuit-tracing-with-transcoders. It stands in for a missing engine method (see OMAI_ENGINE_GAPS.md,
 * interpreting-transformers-2: `attributionGraph`): the graph of a model whose feed-forward layers are replaced by
 * transcoders, with edges `a_s (d_s · e_t)` between active features, pruned by each edge's share of its target's input.
 *
 * The model reads one token, a city, and must output the capital of the city's state: Dallas and Houston lie in Texas
 * (capital Austin), Oakland and Fresno in California (Sacramento), Buffalo and Ithaca in New York (Albany). The residual
 * stream has 24 dimensions and holds 12 seeded random unit directions, one per city, state and capital, so the
 * directions overlap and every read picks up a little of everything. Transcoder 1 has a feature per state, which reads
 * the two cities of the state and writes the state's direction, and a Dallas feature, which writes a little of Austin's
 * direction straight away (a shortcut). Transcoder 2 has a "say capital" feature per state, which reads the state and
 * writes its capital, pushing the other two capitals down. The output layer reads the capital directions.
 */
import { keyFromPath, normal } from 'omai-engine/random'
import { matmul, relu, softmax, tensor, toArray, toFlat } from 'omai-engine/tensor'

export const CITIES = ['Dallas', 'Houston', 'Oakland', 'Fresno', 'Buffalo', 'Ithaca'] as const
export const STATES = ['Texas', 'California', 'New York'] as const
export const CAPITALS = ['Austin', 'Sacramento', 'Albany'] as const
/** The state of each city. */
export const STATE_OF = [0, 0, 1, 1, 2, 2] as const

/** Width of the residual stream. */
export const DIM = 24
/** Seed of the planted directions. */
const SEED = 10
/** Encoder gain and bias of every feature, and the decoder gains. */
const GAIN = 1.4
const BIAS = -0.3
const SHORTCUT = 0.6
const SAY = 2
const INHIBIT = 0.5
const READOUT = 2

/** A node of the graph. */
export interface GraphNode {
  readonly id: string
  readonly label: string
  /** 0: the token embedding, 1 and 2: transcoder features, 3: output logits. */
  readonly layer: 0 | 1 | 2 | 3
  /** Activation of a feature, the logit of an output, 1 for the embedding. */
  readonly value: number
  /** The feature was set by an intervention. */
  readonly clamped: boolean
}

/** A direct linear effect of one node on another. */
export interface GraphEdge {
  readonly from: string
  readonly to: string
  /** `a_s (d_s · e_t)`: the source's activation times the virtual weight. */
  readonly weight: number
  /** Share of the target's total absolute input, |weight| / Σ |weights into the target|. */
  readonly share: number
}

/** What to do to transcoder 1's state feature before reading on. */
export type Intervention = 'none' | 'inhibit' | 'swap'

/** The full graph on one prompt and the model's output. */
export interface AttributionGraph {
  readonly city: number
  readonly intervention: Intervention
  readonly nodes: GraphNode[]
  readonly edges: GraphEdge[]
  /** Output probabilities of the three capitals. */
  readonly probabilities: number[]
}

interface Feature {
  readonly id: string
  readonly label: string
  readonly encoder: number[]
  readonly decoder: number[]
}

/** The planted directions (built once). */
interface Planted {
  readonly cities: number[][]
  readonly states: number[][]
  readonly capitals: number[][]
  readonly layer1: Feature[]
  readonly layer2: Feature[]
}

const unit = (v: number[]): number[] => {
  const n = Math.hypot(...v) || 1
  return v.map((x) => x / n)
}
const scaled = (v: readonly number[], c: number): number[] => v.map((x) => x * c)
const plus = (a: readonly number[], b: readonly number[]): number[] => a.map((x, i) => x + (b[i] ?? 0))
/** Dot products of each row of `a` with each row of `b`. */
const dots = (a: number[][], b: number[][]): number[][] =>
  toArray(matmul(tensor(a), tensor(b.length > 0 ? b[0]!.map((_, j) => b.map((r) => r[j] ?? 0)) : []))) as number[][]

let planted: Planted | undefined

function build(): Planted {
  if (planted !== undefined) return planted
  const directions = (stream: number, n: number): number[][] =>
    Array.from({ length: n }, (_, i) => unit(toFlat(normal(keyFromPath(SEED, stream, i), [DIM]))))
  const cities = directions(0, CITIES.length)
  const states = directions(1, STATES.length)
  const capitals = directions(2, CAPITALS.length)
  const layer1: Feature[] = STATES.map((name, k) => ({
    id: `t1-${k}`,
    label: name,
    encoder: scaled(unit(plus(cities[2 * k]!, cities[2 * k + 1]!)), GAIN),
    decoder: states[k]!,
  }))
  layer1.push({
    id: 't1-dallas',
    label: 'Dallas → Austin',
    encoder: scaled(cities[0]!, GAIN),
    decoder: scaled(capitals[0]!, SHORTCUT),
  })
  const layer2: Feature[] = CAPITALS.map((name, k) => ({
    id: `t2-${k}`,
    label: `say ${name}`,
    encoder: scaled(states[k]!, GAIN),
    decoder: capitals.reduce(
      (acc, p, j) => plus(acc, scaled(p, j === k ? SAY : -INHIBIT)),
      new Array<number>(DIM).fill(0),
    ),
  }))
  planted = { cities, states, capitals, layer1, layer2 }
  return planted
}

/**
 * The attribution graph of the planted replacement model on one city (about a millisecond). Activations follow
 * `a = ReLU(x · e + b)` with every bias -0.3; an intervention on transcoder 1 sets the prompt's state feature to minus
 * its activation (`inhibit`) or moves its activation to the next state's feature (`swap`), and the rest is recomputed.
 *
 * @param city - Index into {@link CITIES}.
 * @param intervention - What to do to the state feature.
 * @returns Every active node, every edge between them and the output probabilities.
 */
export function attributionGraph(city: number, intervention: Intervention): AttributionGraph {
  const m = build()
  const x0 = m.cities[city] ?? m.cities[0]!
  const state = STATE_OF[city] ?? 0
  const pre1 =
    dots(
      [x0],
      m.layer1.map((f) => f.encoder),
    )[0] ?? []
  let a1 = toFlat(relu(tensor(pre1.map((v) => v + BIAS))))
  const clamped1 = new Set<number>()
  if (intervention === 'inhibit') {
    a1 = a1.map((v, i) => (i === state ? -v : v))
    clamped1.add(state)
  } else if (intervention === 'swap') {
    const other = (state + 1) % STATES.length
    const v = a1[state] ?? 0
    a1 = a1.map((w, i) => (i === state ? 0 : i === other ? v : w))
    clamped1.add(state).add(other)
  }
  const x1 = m.layer1.reduce((acc, f, i) => plus(acc, scaled(f.decoder, a1[i] ?? 0)), x0)
  const pre2 =
    dots(
      [x1],
      m.layer2.map((f) => f.encoder),
    )[0] ?? []
  const a2 = toFlat(relu(tensor(pre2.map((v) => v + BIAS))))
  const x2 = m.layer2.reduce((acc, f, i) => plus(acc, scaled(f.decoder, a2[i] ?? 0)), x1)
  const readout = m.capitals.map((p) => scaled(p, READOUT))
  const logits = dots([x2], readout)[0] ?? []
  const probabilities = toFlat(softmax(tensor(logits), -1))

  // Virtual weights between every pair of layers, through the residual stream.
  const e1 = m.layer1.map((f) => f.encoder)
  const e2 = m.layer2.map((f) => f.encoder)
  const d1 = m.layer1.map((f) => f.decoder)
  const d2 = m.layer2.map((f) => f.decoder)
  const w01 = dots([x0], e1)[0] ?? []
  const w02 = dots([x0], e2)[0] ?? []
  const w03 = dots([x0], readout)[0] ?? []
  const w12 = dots(d1, e2)
  const w13 = dots(d1, readout)
  const w23 = dots(d2, readout)

  const active1 = m.layer1.map((_, i) => i).filter((i) => (a1[i] ?? 0) !== 0 || clamped1.has(i))
  const active2 = m.layer2.map((_, i) => i).filter((i) => (a2[i] ?? 0) !== 0)
  const nodes: GraphNode[] = [
    { id: 'emb', label: CITIES[city] ?? '', layer: 0, value: 1, clamped: false },
    ...active1.map((i) => ({
      id: m.layer1[i]!.id,
      label: m.layer1[i]!.label,
      layer: 1 as const,
      value: a1[i] ?? 0,
      clamped: clamped1.has(i),
    })),
    ...active2.map((i) => ({
      id: m.layer2[i]!.id,
      label: m.layer2[i]!.label,
      layer: 2 as const,
      value: a2[i] ?? 0,
      clamped: false,
    })),
    ...CAPITALS.map((name, j) => ({
      id: `out-${j}`,
      label: name,
      layer: 3 as const,
      value: logits[j] ?? 0,
      clamped: false,
    })),
  ]
  const raw: { from: string; to: string; weight: number }[] = []
  // A clamped feature's activation is set from outside, so nothing upstream explains it.
  for (const i of active1) if (!clamped1.has(i)) raw.push({ from: 'emb', to: m.layer1[i]!.id, weight: w01[i] ?? 0 })
  for (const j of active2) {
    raw.push({ from: 'emb', to: m.layer2[j]!.id, weight: w02[j] ?? 0 })
    for (const i of active1)
      raw.push({ from: m.layer1[i]!.id, to: m.layer2[j]!.id, weight: (a1[i] ?? 0) * (w12[i]?.[j] ?? 0) })
  }
  CAPITALS.forEach((_, k) => {
    raw.push({ from: 'emb', to: `out-${k}`, weight: w03[k] ?? 0 })
    for (const i of active1)
      raw.push({ from: m.layer1[i]!.id, to: `out-${k}`, weight: (a1[i] ?? 0) * (w13[i]?.[k] ?? 0) })
    for (const j of active2)
      raw.push({ from: m.layer2[j]!.id, to: `out-${k}`, weight: (a2[j] ?? 0) * (w23[j]?.[k] ?? 0) })
  })
  const totals = new Map<string, number>()
  for (const e of raw) totals.set(e.to, (totals.get(e.to) ?? 0) + Math.abs(e.weight))
  const edges = raw.map((e) => ({ ...e, share: Math.abs(e.weight) / Math.max(totals.get(e.to) ?? 0, 1e-12) }))
  return { city, intervention, nodes, edges, probabilities }
}

/** The graph after pruning: the edges and nodes kept at one threshold. */
export interface PrunedGraph {
  readonly nodes: GraphNode[]
  readonly edges: GraphEdge[]
}

/**
 * Keep the edges whose share of their target's input is at least `threshold`, then drop, until nothing changes,
 * every feature left with no incoming or no outgoing edge. The embedding and the output nodes always stay.
 *
 * @param graph - The full graph.
 * @param threshold - The least share kept, in [0, 1].
 * @returns The pruned graph.
 */
export function pruneGraph(graph: AttributionGraph, threshold: number): PrunedGraph {
  let edges = graph.edges.filter((e) => e.share >= threshold && e.weight !== 0)
  let nodes = graph.nodes
  for (let pass = 0; pass < 4; pass++) {
    const keep = new Set(
      nodes
        .filter(
          (n) =>
            n.layer === 0 ||
            n.layer === 3 ||
            ((n.clamped || edges.some((e) => e.to === n.id)) && edges.some((e) => e.from === n.id)),
        )
        .map((n) => n.id),
    )
    nodes = nodes.filter((n) => keep.has(n.id))
    edges = edges.filter((e) => keep.has(e.from) && keep.has(e.to))
  }
  return { nodes, edges }
}
