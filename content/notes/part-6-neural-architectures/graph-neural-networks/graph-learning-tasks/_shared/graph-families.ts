/**
 * Small graphs of three families for graph classification: cycles, stars and random recursive trees, cycling through
 * the families by index, with sizes drawn uniformly. Cycles and stars are the engine's generators; a random recursive
 * tree joins each new node k to an earlier node drawn uniformly (the engine has no generator for it).
 */
import { cycleGraph, starGraph, type Graph } from 'omai-engine/graph'
import { keyFromPath, uniform } from 'omai-engine/random'
import type { EdgeListGraph } from './graph-batch'

export const FAMILY_NAMES = ['cycle', 'star', 'tree'] as const

/** The graphs with the family (0 cycle, 1 star, 2 tree) and node count of each. */
export type GraphFamilies = { graphs: EdgeListGraph[]; family: number[]; size: number[] }

const plain = (g: Graph): EdgeListGraph => ({
  nodes: g.n,
  edges: g.edges.map((e) => ({ from: e.source, to: e.target })),
  directed: false,
})

/**
 * `count` graphs, graph i of family i mod 3, each with a node count drawn uniformly from minNodes..maxNodes (a star
 * of n nodes has n − 1 leaves).
 */
export function graphFamilies(
  name: string,
  options: { count: number; minNodes: number; maxNodes: number },
): GraphFamilies {
  const { count, minNodes, maxNodes } = options
  const u = Array.from(uniform(keyFromPath(0, name, 'size'), [count]).data)
  const out: GraphFamilies = { graphs: [], family: [], size: [] }
  for (let i = 0; i < count; i++) {
    const f = i % 3
    const n = minNodes + Math.floor(u[i] * (maxNodes - minNodes + 1))
    if (f === 0) out.graphs.push(plain(cycleGraph(n)))
    else if (f === 1) out.graphs.push(plain(starGraph(n - 1)))
    else {
      const parent = Array.from(uniform(keyFromPath(0, name, 'tree', i), [n - 1]).data)
      out.graphs.push({
        nodes: n,
        edges: parent.map((p, k) => ({ from: Math.floor(p * (k + 1)), to: k + 1 })),
        directed: false,
      })
    }
    out.family.push(f)
    out.size.push(n)
  }
  return out
}
