/**
 * Several small graphs as one batch for omai's message-passing layers (layout only): the disjoint union as a PyTorch
 * Geometric edge index `[2, E]` (an undirected edge listed once each way, so it carries a message in both directions),
 * the graph each node came from, and the node offsets. Shared by the molecule and readout runs, whose graphs come from
 * aifn-methods' generators as plain edge lists.
 */

/** A graph as plain data: a node count and an edge list, directed unless `directed` is false (aifn's convention). */
export type EdgeListGraph = {
  readonly nodes: number
  readonly edges: readonly { readonly from: number; readonly to: number }[]
  readonly directed?: boolean
}

/** The union of a list of graphs, numbered graph by graph. */
export type GraphBatch = {
  /** The edge index `[2, E]`: row 0 the sources, row 1 the targets. */
  readonly edgeIndex: [number[], number[]]
  /** The graph of every node. */
  readonly batch: number[]
  /** The number of graphs. */
  readonly graphs: number
  /** The number of nodes in the union. */
  readonly nodes: number
  /** The index of each graph's first node in the union. */
  readonly offsets: number[]
}

/** Join graphs into one disjoint union with its batch vector. */
export function batchGraphs(gs: readonly EdgeListGraph[]): GraphBatch {
  const source: number[] = []
  const target: number[] = []
  const batch: number[] = []
  const offsets: number[] = []
  let nodes = 0
  gs.forEach((g, b) => {
    offsets.push(nodes)
    for (const e of g.edges) {
      source.push(nodes + e.from)
      target.push(nodes + e.to)
      if (g.directed === false && e.from !== e.to) {
        source.push(nodes + e.to)
        target.push(nodes + e.from)
      }
    }
    for (let v = 0; v < g.nodes; v++) batch.push(b)
    nodes += g.nodes
  })
  return { edgeIndex: [source, target], batch, graphs: gs.length, nodes, offsets }
}
