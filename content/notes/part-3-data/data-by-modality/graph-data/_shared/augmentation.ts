/**
 * Graph augmentation on a small attributed graph, composed from omai-engine calls: a two-community contextual
 * stochastic block model (`makeContextualSbm`), one augmented view by DropEdge (`dropEdge`) and node feature masking,
 * the view's edge homophily and connected components (`homophily`, `connectedComponents`), and the relative
 * Dirichlet energy of features propagated through GCN layers on the full graph or on a fresh DropEdge draw per layer
 * (`propagate`, `dirichletEnergy` with the GCN normalisation).
 */

import { makeContextualSbm } from 'omai-engine/datasets'
import { connectedComponents, dirichletEnergy, graph, homophily, propagate } from 'omai-engine/graph'
import { dropEdge } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toArray, toFlat } from 'omai-engine/tensor'

/** An undirected attributed graph: each edge listed once, features `[n, f]`, a community per node. */
export interface AttributedGraph {
  readonly n: number
  readonly edges: readonly (readonly [number, number])[]
  readonly features: readonly (readonly number[])[]
  readonly labels: readonly number[]
}

/** Nodes per community, edge probabilities within and across, feature count and mean length. */
export const BLOCK = 20
export const P_IN = 0.3
export const P_OUT = 0.04
export const FEATURES = 8
export const MU = 2

/** Two communities of `BLOCK` nodes, `FEATURES` Gaussian features per node around a community mean of length `MU`. */
export function twoCommunityGraph(seed = 1): AttributedGraph {
  const g = makeContextualSbm(keyFromPath(seed, 0), {
    sizes: [BLOCK, BLOCK],
    pIn: P_IN,
    pOut: P_OUT,
    order: 'blocks',
    features: FEATURES,
    mu: MU,
    meanDirection: 'random',
  }).data.graphs[0]
  const edges = g ? (toArray(g.edges) as [number, number][]) : []
  const features = g?.nodeFeatures ? (toArray(g.nodeFeatures) as number[][]) : []
  const labels = g?.nodeLabels ? Array.from(toFlat(g.nodeLabels), Number) : []
  return { n: labels.length, edges, features, labels }
}

/** The engine graph of an edge list over `n` nodes (isolated nodes kept). */
const asGraph = (n: number, edges: readonly (readonly [number, number])[]) =>
  graph(
    edges.map(([a, b]) => [a, b] as [number, number]),
    { nodes: n },
  )

/** The edges DropEdge keeps, one Bernoulli draw per undirected edge. */
function keptEdges(edges: readonly (readonly [number, number])[], p: number, draw: number, part: number): boolean[] {
  if (edges.length === 0) return []
  const index = [edges.map((e) => e[0]), edges.map((e) => e[1])]
  return Array.from(toFlat(dropEdge(keyFromPath(draw, part), index, p).mask), Boolean)
}

/**
 * Random edge addition (PyTorch Geometric's add_random_edge): `round(share · |E|)` new undirected edges between
 * distinct nodes not yet joined, drawn uniformly. Stands in for a missing engine function (OMAI_ENGINE_GAPS.md,
 * graph-data-1).
 */
export function addRandomEdges(
  n: number,
  edges: readonly (readonly [number, number])[],
  share: number,
  draw: number,
): [number, number][] {
  const want = Math.round(share * edges.length)
  const seen = new Set(edges.map(([a, b]) => Math.min(a, b) * n + Math.max(a, b)))
  const gen = new Generator(keyFromPath(draw, 3))
  const added: [number, number][] = []
  // Draw candidate pairs in batches; a fixed number of rounds bounds the loop on a nearly complete graph.
  for (let round = 0; round < 20 && added.length < want; round++) {
    const u = toFlat(gen.uniform([2 * 4 * (want - added.length)]))
    for (let i = 0; i + 1 < u.length && added.length < want; i += 2) {
      const a = Math.floor(u[i] * n)
      const b = Math.floor(u[i + 1] * n)
      const id = Math.min(a, b) * n + Math.max(a, b)
      if (a === b || seen.has(id)) continue
      seen.add(id)
      added.push([Math.min(a, b), Math.max(a, b)])
    }
  }
  return added
}

/** One augmented view and what it does to the graph. */
export interface AugmentedView {
  /** Per input edge: kept by DropEdge. */
  readonly kept: boolean[]
  /** New edges from random edge addition. */
  readonly added: [number, number][]
  /** Per node: features replaced by the mask token. */
  readonly masked: boolean[]
  /** Masked nodes with no kept neighbour: one round of message passing cannot refill their features. */
  readonly stranded: number[]
  /** Edges in the view: kept plus added. */
  readonly edgeCount: number
  /** Edge homophily of the view (NaN with no edges). */
  readonly homophily: number
  readonly components: number
  readonly isolated: number
}

/**
 * Drop each edge with probability `pEdge`, add `pAdd · |E|` random edges, and mask each node's features with
 * probability `pMask` (node feature masking: a stand-in for a missing engine function, see OMAI_ENGINE_GAPS.md).
 */
export function augmentView(
  g: AttributedGraph,
  pEdge: number,
  pAdd: number,
  pMask: number,
  draw: number,
): AugmentedView {
  const kept = keptEdges(g.edges, pEdge, draw, 1)
  const added = addRandomEdges(g.n, g.edges, pAdd, draw)
  const masked = Array.from(toFlat(new Generator(keyFromPath(draw, 2)).uniform([g.n])), (u) => u < pMask)
  const edges = [...g.edges.filter((_, i) => kept[i]), ...added]
  const view = asGraph(g.n, edges)
  const degree = new Array<number>(g.n).fill(0)
  for (const [a, b] of edges) {
    degree[a]++
    degree[b]++
  }
  const hasKeptUnmaskedNeighbour = new Array<boolean>(g.n).fill(false)
  for (const [a, b] of edges) {
    if (!masked[b]) hasKeptUnmaskedNeighbour[a] = true
    if (!masked[a]) hasKeptUnmaskedNeighbour[b] = true
  }
  return {
    kept,
    added,
    masked,
    stranded: masked.flatMap((m, i) => (m && !hasKeptUnmaskedNeighbour[i] ? [i] : [])),
    edgeCount: edges.length,
    homophily: edges.length > 0 ? homophily(view, g.labels) : Number.NaN,
    components: connectedComponents(view).count,
    isolated: degree.filter((d) => d === 0).length,
  }
}

/** The GCN Dirichlet energy of `h` on `full` over its squared norm: 0 when the features are fully smoothed. */
function relativeEnergy(full: ReturnType<typeof asGraph>, h: number[][]): number {
  let norm = 0
  for (const row of h) for (const v of row) norm += v * v
  return norm > 0 ? item(dirichletEnergy(full, h, { normalisation: 'gcn' })) / norm : 0
}

/**
 * The relative Dirichlet energy (measured on the full graph) of the features after 0 .. `depth` GCN propagation steps
 * without weights: on the full graph, and with a fresh DropEdge draw of rate `pEdge` at every layer (the geometric
 * mean over `draws` runs).
 */
export function smoothingByDepth(
  g: AttributedGraph,
  pEdge: number,
  depth: number,
  draws: number,
  seed: number,
): { readonly full: number[]; readonly dropEdge: number[] } {
  const full = asGraph(g.n, g.edges)
  const x = g.features.map((r) => [...r])
  const fullCurve: number[] = [relativeEnergy(full, x)]
  let h = x
  for (let l = 1; l <= depth; l++) {
    h = toArray(propagate(full, h)) as number[][]
    fullCurve.push(relativeEnergy(full, h))
  }
  const logSum = new Array<number>(depth + 1).fill(0)
  for (let d = 0; d < draws; d++) {
    let hd = x
    logSum[0] += Math.log(relativeEnergy(full, hd))
    for (let l = 1; l <= depth; l++) {
      const kept = keptEdges(g.edges, pEdge, seed, 1000 * (d + 1) + l)
      const layer = asGraph(
        g.n,
        g.edges.filter((_, i) => kept[i]),
      )
      hd = toArray(propagate(layer, hd)) as number[][]
      logSum[l] += Math.log(Math.max(relativeEnergy(full, hd), 1e-300))
    }
  }
  return { full: fullCurve, dropEdge: logSum.map((s) => Math.exp(s / draws)) }
}
