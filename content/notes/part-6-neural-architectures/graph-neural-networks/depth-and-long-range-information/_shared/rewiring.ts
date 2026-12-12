/**
 * Graph rewiring against oversquashing, composed from omai-engine calls: first-order spectral rewiring (FoSR,
 * Karhadkar, Banerjee and Montúfar 2023), which omai-engine does not have yet (gap GR-1).
 */
import { adjacencyMatrix, graph, type Graph, normalisedAdjacency } from 'omai-engine/graph'
import { eigh } from 'omai-engine/numerics/linalg'
import { toArray } from 'omai-engine/tensor'

/**
 * First-order spectral rewiring: add up to `count` edges, one at a time, each the non-edge $(i, j)$ of the current
 * graph with the smallest $x_i x_j / \sqrt{(1 + d_i)(1 + d_j)}$, where $\xvec$ is the eigenvector of the second largest
 * eigenvalue of the normalised adjacency $\Dmat^{-1/2}\Amat\Dmat^{-1/2}$ and $d$ the degrees; ties go to the smaller
 * $(i, j)$. Stops early when the graph is complete.
 *
 * @param edges The undirected edges, each once.
 * @param n The number of nodes.
 * @param count The number of edges to add.
 * @returns The added edges, in the order they were added.
 */
export function fosrRewire(
  edges: readonly (readonly [number, number])[],
  n: number,
  count: number,
): [number, number][] {
  const current = edges.map(([a, b]): [number, number] => [a, b])
  const added: [number, number][] = []
  for (let step = 0; step < count; step++) {
    const g = graph(current, { nodes: n })
    const a = toArray(adjacencyMatrix(g)) as number[][]
    const d = a.map((row) => row.reduce((s, v) => s + v, 0))
    const vectors = toArray(eigh(normalisedAdjacency(g)).eigenvectors) as number[][]
    // eigh sorts ascending: the second largest eigenvalue's vector is the second column from the right.
    const x = vectors.map((row) => row[n - 2])
    let best: [number, number] | null = null
    let bestScore = Infinity
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) {
        if (a[i][j] !== 0) continue
        const score = (x[i] * x[j]) / Math.sqrt((1 + d[i]) * (1 + d[j]))
        if (score < bestScore - 1e-12) {
          bestScore = score
          best = [i, j]
        }
      }
    if (!best) break
    added.push(best)
    current.push(best)
  }
  return added
}

/** The graph with one extra node, numbered n, joined to every node. */
export function withVirtualNode(edges: readonly (readonly [number, number])[], n: number): Graph {
  return graph(
    [
      ...edges.map(([a, b]): [number, number] => [a, b]),
      ...Array.from({ length: n }, (_, i): [number, number] => [i, n]),
    ],
    {
      nodes: n + 1,
    },
  )
}
