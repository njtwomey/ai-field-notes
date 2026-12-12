import {
  dirichletEnergy as energy,
  inverseGraphFourierTransform,
  kNearestNeighbourGraph,
  laplacian,
  type Graph,
} from 'omai-engine/graph'
import { eigh } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, matmul, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/**
 * The graph the spectral figures of this chapter share: 30 "sensors" on a jittered 6 × 5 grid, each joined to its
 * 3 nearest neighbours (symmetrised, unweighted). The fixed key gives a connected graph with 54 edges and distinct
 * Laplacian eigenvalues.
 */
export const COLS = 6
export const ROWS = 5
export const N = COLS * ROWS

const jitter = toArray(
  new Generator(keyFromPath(0, 'gnn-foundations/sensors/90')).uniform([N, 2], -0.3, 0.3),
) as number[][]
export const POSITIONS: [number, number][] = jitter.map(([a, b], i) => [(i % COLS) + a, Math.floor(i / COLS) + b])
export const GRAPH: Graph = kNearestNeighbourGraph(POSITIONS, 3)
export const EDGES: [number, number][] = GRAPH.edges.map((e) => [e.source, e.target])
export const EDGE_SEGMENTS = EDGES.map(([i, j]) => ({ from: POSITIONS[i], to: POSITIONS[j] }))
export const XS = POSITIONS.map((p) => p[0])
export const YS = POSITIONS.map((p) => p[1])

/** The unnormalised Laplacian of the edge counts, L = D − A. */
export const LAPLACIAN: Value = laplacian(GRAPH, { weighted: false })

const decomposition = eigh(LAPLACIAN)
const ascending = toFlat(decomposition.eigenvalues)
const columns = toArray(decomposition.eigenvectors) as number[][]

/** Eigenvalues in ascending order: λ₀ = 0 ≤ λ₁ ≤ … ≤ λ_{N−1}. */
export const EIGENVALUES: number[] = ascending.map((v) => Math.max(0, v))

/**
 * Eigenvectors in the same order, EIGENVECTORS[k][i] = u_k(i). Each is signed so that its value at node 0 is
 * non-negative, so neighbouring frequencies keep a consistent orientation.
 */
export const EIGENVECTORS: number[][] = EIGENVALUES.map((_, k) => {
  const col = columns.map((row) => row[k])
  return col[0] < 0 ? col.map((v) => -v) : col
})

/** The Fourier basis U with these signs: column k is u_k. */
const BASIS = tensor(Array.from({ length: N }, (_, i) => EIGENVECTORS.map((u) => u[i])))

/** The graph Fourier transform x̂_k = u_kᵀ x. */
export function graphFourier(x: readonly number[]): number[] {
  return toFlat(matmul(tensor([[...x]]), BASIS))
}

/** The inverse transform x = Σ_k x̂_k u_k. */
export function inverseGraphFourier(xhat: readonly number[]): number[] {
  return toFlat(inverseGraphFourierTransform(BASIS, [...xhat]))
}

/** The Dirichlet energy xᵀ L x = Σ over edges of (x_i − x_j)². */
export function dirichletEnergy(x: readonly number[]): number {
  return item(energy(LAPLACIAN, [...x]))
}

/** The number of edges whose endpoints have values of opposite sign (zero crossings of a graph signal). */
export function signChanges(x: readonly number[]): number {
  return EDGES.reduce((s, [i, j]) => s + (x[i] * x[j] < 0 ? 1 : 0), 0)
}
