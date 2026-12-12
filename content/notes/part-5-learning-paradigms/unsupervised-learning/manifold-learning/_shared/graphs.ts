/**
 * Neighbour graphs for the manifold-learning figures, composed from engine calls: the undirected k-nearest-neighbour
 * graph, its shortest-path (geodesic) distances, its connected components, and a heat-kernel Laplacian eigenmap with its
 * eigenvalues. Every function takes rows of data and suits a few hundred points.
 */
import { connectedComponents, floydWarshall, graph } from 'omai-engine/graph'
import { neighbourEdges } from 'omai-engine/manifold'
import { eigh } from 'omai-engine/numerics/linalg'
import { toArray, toFlat } from 'omai-engine/tensor'

/** An undirected edge [i, j, length] with i < j. */
export type Edge = [number, number, number]

/** The symmetrised k-nearest-neighbour graph: an edge wherever j is among the k nearest of i or i among those of j. */
export function neighbourGraph(x: readonly (readonly number[])[], k: number): Edge[] {
  const seen = new Set<number>()
  const n = x.length
  const out: Edge[] = []
  for (const [i, j, d] of neighbourEdges(
    x.map((r) => [...r]),
    k,
  ).edges) {
    const a = Math.min(i, j)
    const b = Math.max(i, j)
    if (seen.has(a * n + b)) continue
    seen.add(a * n + b)
    out.push([a, b, d])
  }
  return out
}

/** The number of connected components of a graph on n nodes. */
export function componentCount(n: number, edges: readonly Edge[]): number {
  return connectedComponents(
    graph(
      edges.map(([i, j, d]) => [i, j, d] as [number, number, number]),
      { nodes: n },
    ),
  ).count
}

/**
 * All-pairs shortest-path lengths through the graph (engine Floyd-Warshall). Unreachable pairs are Infinity, where the
 * engine's `geodesicDistances` throws, so a figure can show what a disconnected graph does.
 */
export function graphDistances(n: number, edges: readonly Edge[]): number[][] {
  const g = graph(
    edges.map(([i, j, d]) => [i, j, d] as [number, number, number]),
    { nodes: n, duplicates: 'min' },
  )
  return toArray(floydWarshall(g).distance) as number[][]
}

/**
 * Laplacian eigenmaps with heat-kernel weights on the k-nearest-neighbour graph (Belkin and Niyogi 2003):
 * w_ij = exp(-|x_i - x_j|^2 / width) on the graph's edges (width Infinity gives the 0/1 weights), and the bottom
 * non-constant solutions of L f = lambda D f, from the engine's symmetric eigensolver on D^(-1/2) W D^(-1/2). Stands in
 * for a heat-kernel affinity and the eigenvalues, which the engine's `spectralEmbedding` does not offer.
 *
 * @returns The embedding [n, m] (column c is f_(c+1)), the generalised eigenvalues lambda_1..lambda_m, lambda_0 and
 *   the edges with their weights.
 */
export function heatEigenmaps(
  x: readonly (readonly number[])[],
  k: number,
  width: number,
  m: number,
): { embedding: number[][]; eigenvalues: number[]; zero: number; edges: Edge[]; weights: number[] } {
  const n = x.length
  const edges = neighbourGraph(x, k)
  const weights = edges.map(([, , d]) => (Number.isFinite(width) ? Math.exp((-d * d) / width) : 1))
  const w = Array.from({ length: n }, () => new Float64Array(n))
  edges.forEach(([i, j], e) => {
    w[i][j] = weights[e]
    w[j][i] = weights[e]
  })
  const degree = w.map((row) => row.reduce((s, v) => s + v, 0))
  const s = w.map((row, i) => Array.from(row, (v, j) => v / Math.sqrt(degree[i] * degree[j])))
  const { eigenvalues, eigenvectors } = eigh(s)
  // eigh sorts ascending: the largest eigenvalue mu of D^(-1/2) W D^(-1/2) is the smallest lambda = 1 - mu.
  const mu = toFlat(eigenvalues)
  const v = toArray(eigenvectors) as number[][]
  const cols = Array.from({ length: m }, (_, c) => n - 2 - c)
  return {
    embedding: v.map((row, i) => cols.map((c) => row[c] / Math.sqrt(degree[i]))),
    eigenvalues: cols.map((c) => 1 - mu[c]),
    zero: 1 - mu[n - 1],
    edges,
    weights,
  }
}
