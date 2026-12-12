/**
 * Colour refinement for the expressiveness figures, on omai-engine's joint Weisfeiler-Leman refinement (one canonical
 * numbering shared by several graphs), the DS-WL test of subgraph bags (Bevilacqua et al. 2022) composed from it, and
 * the folklore 2-WL test on omai's adjacency matrices. The bags, DS-WL and 2-FWL stand in for missing engine functions
 * (OMAI_ENGINE_GAPS.md GR-2: `subgraphBag`, `subgraphWeisfeilerLehman`, `folkloreWeisfeilerLehman2`).
 */
import { adjacencyMatrix, graph, type Graph, kHopNeighbourhood, weisfeilerLehmanJoint } from 'omai-engine/graph'
import { toFlat } from 'omai-engine/tensor'
import type { Drawn } from './graph-pairs'

/** Colour refinement of several graphs, every round up to and including the first that splits no colour class. */
export interface Refinement {
  /** `colours[round][graph][node]`, numbered 0, 1, ... across all the graphs; round 0 holds the initial colours. */
  colours: number[][][]
  /** The number of distinct colours after each round. */
  classes: number[]
  /** `histograms[round][graph][colour]`. */
  histograms: number[][][]
  /** The stable round: the first that splits no colour class (the last round held). */
  stable: number
  /** The first round at which some graph's histogram differs from the first graph's, or -1. */
  distinguishedAt: number
}

/**
 * Colour refinement (1-WL) of several graphs with one shared palette, every round up to the stable one.
 *
 * @param graphs The graphs.
 * @param nodeLabels Initial labels, one array per graph (default: all nodes alike).
 * @returns The colours, classes and histograms of every round, the stable round and the first separating round.
 */
export function refine(graphs: readonly Graph[], nodeLabels?: readonly ArrayLike<number>[]): Refinement {
  const labels = nodeLabels === undefined ? {} : { nodeLabels }
  // The automatic run stops before the round that splits nothing; asking for that many rounds keeps it too.
  const rounds = weisfeilerLehmanJoint(graphs, labels).colours.length
  const r = weisfeilerLehmanJoint(graphs, { ...labels, rounds })
  const firsts = r.distinguishedAt[0] ?? []
  const separated = firsts.filter((v) => v >= 0)
  return {
    colours: r.colours,
    classes: r.classes,
    histograms: r.histograms,
    stable: rounds,
    distinguishedAt: separated.length > 0 ? Math.min(...separated) : -1,
  }
}

/** How a graph becomes a bag of subgraphs. */
export type SubgraphPolicy = 'node-deleted' | 'edge-deleted' | 'ego'

/** One subgraph of a bag: all n nodes, fewer edges. */
export interface Subgraph {
  graph: Graph
  /** Its edges, each once. */
  edges: [number, number][]
  /** Initial colours: 1 at a marked ego root, else 0. */
  initial: number[]
  /** The deleted node or the ego root, or -1. */
  node: number
}

/**
 * The bag of subgraphs a policy selects (Bevilacqua et al. 2022, §2.2): delete every edge at one node (one subgraph
 * per node), delete one edge (one per edge), or keep the edges inside the depth-1 neighbourhood of a root, the root
 * marked by its own initial colour (EGO+). Every subgraph keeps all n nodes.
 *
 * @param d The drawn graph.
 * @param policy The policy.
 * @returns The subgraphs, in node order (edge order for edge deletion).
 */
export function subgraphBag(d: Drawn, policy: SubgraphPolicy): Subgraph[] {
  const n = d.pos.length
  const edges = d.edges.map(([a, b]): [number, number] => [a, b])
  const make = (kept: [number, number][], node: number, initial: number[]): Subgraph => ({
    graph: graph(kept, { nodes: n }),
    edges: kept,
    initial,
    node,
  })
  const zeros = () => new Array<number>(n).fill(0)
  if (policy === 'node-deleted')
    return Array.from({ length: n }, (_, v) =>
      make(
        edges.filter(([a, b]) => a !== v && b !== v),
        v,
        zeros(),
      ),
    )
  if (policy === 'edge-deleted')
    return edges.map((_, k) =>
      make(
        edges.filter((_, j) => j !== k),
        -1,
        zeros(),
      ),
    )
  return Array.from({ length: n }, (_, root) => {
    const near = new Set(kHopNeighbourhood(d.graph, root, 1))
    const initial = zeros()
    initial[root] = 1
    return make(
      edges.filter(([a, b]) => near.has(a) && near.has(b)),
      root,
      initial,
    )
  })
}

/**
 * The DS-WL test (Bevilacqua et al. 2022, §3.1): colour refinement of every subgraph of both bags with one palette,
 * then a comparison of the two bags as multisets of stable colour histograms.
 *
 * @param pair The two drawn graphs.
 * @param policy The selection policy.
 * @returns The two bags and whether the multisets of histograms differ.
 */
export function subgraphWeisfeilerLeman(
  pair: readonly [Drawn, Drawn],
  policy: SubgraphPolicy,
): { subgraphs: [Subgraph[], Subgraph[]]; distinguished: boolean } {
  const subgraphs: [Subgraph[], Subgraph[]] = [subgraphBag(pair[0], policy), subgraphBag(pair[1], policy)]
  const flat = [...subgraphs[0], ...subgraphs[1]]
  const wl = weisfeilerLehmanJoint(
    flat.map((s) => s.graph),
    { nodeLabels: flat.map((s) => s.initial) },
  )
  const last = wl.histograms[wl.histograms.length - 1] ?? []
  const keys = last.map((h) => h.join(','))
  const left = keys.slice(0, subgraphs[0].length).sort().join('|')
  const right = keys.slice(subgraphs[0].length).sort().join('|')
  return { subgraphs, distinguished: left !== right }
}

/** The folklore 2-WL test of several graphs: colours of ordered pairs of nodes, every round up to the stable one. */
export interface PairRefinement {
  /** `pairColours[round][graph][u * n + v]`, numbered 0, 1, ... across all the graphs; round 0 holds the atomic types. */
  pairColours: number[][][]
  /** The number of distinct pair colours after each round. */
  classes: number[]
  /** `histograms[round][graph][colour]`. */
  histograms: number[][][]
  /** The stable round: the first that splits no colour class (the last round held). */
  stable: number
  /** The first round at which some graph's histogram differs from the first graph's, or -1. */
  distinguishedAt: number
}

/** Distinct signatures sorted and numbered 0, 1, ... across all the graphs, as omai's canonical numbering does. */
function numberSignatures(signatures: readonly string[][]): { colours: number[][]; classes: number } {
  const distinct = [...new Set(signatures.flat())].sort()
  const index = new Map(distinct.map((s, i) => [s, i]))
  return { colours: signatures.map((sig) => sig.map((s) => index.get(s) ?? -1)), classes: distinct.length }
}

/**
 * The folklore 2-dimensional Weisfeiler-Leman test (2-FWL), as strong as 3-WL. Every ordered pair (u, v) of an
 * undirected graph starts with its atomic type (u = v, adjacent or not), and each round recolours it by its colour and
 * the multiset over all nodes w of the colour pairs (c(u, w), c(w, v)), with one palette across the graphs, until a
 * round splits no colour class. A round costs O(n³) per graph, so it suits graphs of a few dozen nodes.
 *
 * @param graphs The undirected graphs.
 * @param rounds The largest number of rounds (default the largest node count).
 * @returns The pair colours, class counts and histograms of every round, the stable round and the first separating one.
 */
export function folkloreWeisfeilerLehman2(graphs: readonly Graph[], rounds?: number): PairRefinement {
  const adjacent = graphs.map((g) => toFlat(adjacencyMatrix(g, { weighted: false })))
  const limit = rounds ?? Math.max(1, ...graphs.map((g) => g.n))
  const pad = (c: number) => String(c).padStart(8, '0')
  const first = numberSignatures(
    graphs.map((g, k) =>
      Array.from({ length: g.n * g.n }, (_, i) =>
        i % (g.n + 1) === 0 ? 'equal' : (adjacent[k]?.[i] ?? 0) > 0 ? 'adjacent' : 'apart',
      ),
    ),
  )
  const pairColours = [first.colours]
  const classes = [first.classes]
  let stable = 0
  for (let t = 1; t <= limit; t++) {
    const prev = pairColours[t - 1]
    const next = numberSignatures(
      graphs.map((g, k) => {
        const n = g.n
        const c = prev[k]
        return Array.from({ length: n * n }, (_, i) => {
          const u = Math.floor(i / n)
          const v = i % n
          const pairs = Array.from({ length: n }, (_, w) => `${pad(c[u * n + w])}:${pad(c[w * n + v])}`).sort()
          return `${pad(c[i])}|${pairs.join(',')}`
        })
      }),
    )
    pairColours.push(next.colours)
    classes.push(next.classes)
    stable = t
    if (next.classes === classes[t - 1]) break
  }
  const histograms = pairColours.map((cs, t) =>
    cs.map((colours) => {
      const h = new Array<number>(classes[t]).fill(0)
      for (const c of colours) h[c] += 1
      return h
    }),
  )
  const same = (a: readonly number[], b: readonly number[]) => a.length === b.length && a.every((v, i) => v === b[i])
  const distinguishedAt = graphs.length > 1 ? histograms.findIndex((hs) => hs.some((h) => !same(h, hs[0]))) : -1
  return { pairColours, classes, histograms, stable, distinguishedAt }
}
