/**
 * Graphs and graph matrices shared by the figures of the embeddings-of-structured-data notes: Zachary's karate club
 * with its two factions, a two-community graph with planted roles (hubs, ring members, leaves and a bridge), dense
 * adjacency matrices, the similarity matrices that shallow node embeddings reconstruct (first-order, second-order and
 * random-walk co-occurrence), the empirical estimate of NetMF's walk matrix from sampled walks, the best positive
 * semidefinite low-rank factorisation of a similarity, and a linear probe. Composed from omai-engine calls
 * (`walkMatrix` for NetMF's closed form, `eigh`, `linearModel`, `procrustes`); plain arrays in and out, so the stage
 * worker can use them.
 */

import { karateClub } from 'omai-engine/datasets'
import { walkMatrix } from 'omai-engine/embedding'
import { linearModel } from 'omai-engine/linear'
import { procrustes } from 'omai-engine/numerics/geometry'
import { eigh } from 'omai-engine/numerics/linalg'
import { toArray, toFlat } from 'omai-engine/tensor'

/** An undirected edge between two node indices. */
export type Edge = readonly [number, number]

/** A graph with a community per node and, when planted, a role per node. */
export interface LabelledGraph {
  readonly n: number
  readonly edges: readonly Edge[]
  /** The community of each node (karate club: 0 for Mr. Hi's faction, 1 for the officer's). */
  readonly community: readonly number[]
  /** The planted role of each node, an index into {@link ROLE_NAMES}, when the graph has roles. */
  readonly role?: readonly number[]
}

/** Zachary's karate club: 34 members, 78 friendships, and the faction each member joined after the split. */
export function karate(): LabelledGraph {
  const g = karateClub().graphs[0]
  const edges = g ? (toArray(g.edges) as [number, number][]) : []
  const community = g?.nodeLabels ? Array.from(toFlat(g.nodeLabels), Number) : []
  return { n: community.length, edges, community }
}

/** The roles planted in {@link hubsAndLeaves}. */
export const ROLE_NAMES = ['hub', 'ring member', 'leaf', 'bridge'] as const

/**
 * Two communities of 13 nodes joined by a two-node bridge (28 nodes, 43 edges). In each community a hub (role 0) is
 * joined to eight ring members (role 1), each ring member to the next, and four leaves (role 2) hang off every second
 * ring member. The bridge nodes (role 3) join the fourth ring member of each community. Nodes with the same role sit
 * in both communities, so a method that captures roles puts the two hubs together and the eight leaves together.
 */
export function hubsAndLeaves(): LabelledGraph {
  const edges: Edge[] = []
  const community: number[] = []
  const role: number[] = []
  const build = (offset: number, c: number) => {
    community[offset] = c
    role[offset] = 0
    for (let i = 1; i <= 8; i++) {
      edges.push([offset, offset + i])
      community[offset + i] = c
      role[offset + i] = 1
    }
    for (let i = 1; i <= 8; i++) edges.push([offset + i, offset + 1 + (i % 8)])
    for (let j = 0; j < 4; j++) {
      const leaf = offset + 9 + j
      community[leaf] = c
      role[leaf] = 2
      edges.push([offset + 1 + 2 * j, leaf])
    }
  }
  build(0, 0)
  build(13, 1)
  community[26] = 0
  community[27] = 1
  role[26] = 3
  role[27] = 3
  edges.push([4, 26], [26, 27], [27, 17])
  return { n: 28, edges, community, role }
}

/** The 0/1 adjacency matrix of an undirected graph, `[n, n]`. */
export function adjacency(n: number, edges: readonly Edge[]): number[][] {
  const a = Array.from({ length: n }, () => new Array<number>(n).fill(0))
  for (const [i, j] of edges) {
    a[i][j] = 1
    a[j][i] = 1
  }
  return a
}

/** Degrees (row sums) of a symmetric matrix. */
export const degrees = (a: readonly (readonly number[])[]): number[] => a.map((row) => row.reduce((s, v) => s + v, 0))

/**
 * NetMF's window-averaged walk matrix (Qiu et al. 2018), `vol(G) / (b T) · (P + P² + … + P^T) D⁻¹` with `P = D⁻¹ A`,
 * from the engine's `walkMatrix`. DeepWalk's skip-gram with negative sampling factorises its entrywise logarithm.
 */
export function netmfMatrix(a: readonly (readonly number[])[], window: number, negatives = 1): number[][] {
  return toArray(walkMatrix(a as number[][], { window, negatives })) as number[][]
}

/** The truncated logarithm `log max(M, 1)` that NetMF factorises in place of `log M`, which is `−∞` at zeros. */
export const truncatedLog = (m: readonly (readonly number[])[]): number[][] =>
  m.map((row) => row.map((v) => Math.log(Math.max(v, 1))))

/** The similarity a shallow embedding reconstructs. */
export type Similarity = 'first' | 'second' | 'walk'

/**
 * A node similarity matrix: `first` is the adjacency matrix (first-order proximity); `second` is the cosine
 * similarity of the rows of `A + I`, high for nodes that share neighbours (second-order proximity); `walk` is the
 * truncated logarithm of NetMF's walk matrix with window `window` (random-walk co-occurrence).
 */
export function similarityMatrix(kind: Similarity, a: readonly (readonly number[])[], window: number): number[][] {
  if (kind === 'first') return a.map((row) => [...row])
  if (kind === 'walk') return truncatedLog(netmfMatrix(a, window))
  const rows = a.map((row, i) => row.map((v, j) => (i === j ? 1 : v)))
  const norms = rows.map((row) => Math.sqrt(row.reduce((s, v) => s + v * v, 0)))
  return rows.map((ri, i) => rows.map((rj, j) => ri.reduce((s, v, k) => s + v * rj[k], 0) / (norms[i] * norms[j])))
}

/** A shallow embedding: one row per node and the eigenvalues of the similarity, largest first. */
export interface SpectralEmbedding {
  readonly z: number[][]
  readonly eigenvalues: number[]
}

/**
 * The rows `Z` (`[n, d]`) whose dot products `Z Zᵀ` are the closest rank-d positive semidefinite matrix to a
 * symmetric similarity `S` in squared error: the eigenvectors of the d largest eigenvalues, each scaled by the square
 * root of its eigenvalue clipped at zero. A dot product cannot represent a negative eigenvalue.
 */
export function spectralEmbedding(s: readonly (readonly number[])[], d: number): SpectralEmbedding {
  const { eigenvalues, eigenvectors } = eigh(s as number[][], { symmetrise: true })
  const values = Array.from(toFlat(eigenvalues))
  const vectors = toArray(eigenvectors) as number[][]
  const n = values.length
  const order = Array.from({ length: n }, (_, k) => n - 1 - k)
  const top = order.slice(0, Math.min(d, n))
  const z = vectors.map((row) => top.map((k) => row[k] * Math.sqrt(Math.max(values[k], 0))))
  return { z, eigenvalues: order.map((k) => values[k]) }
}

/** The matrix of dot products `Z Zᵀ`. */
export const gram = (z: readonly (readonly number[])[]): number[][] =>
  z.map((zi) => z.map((zj) => zi.reduce((s, v, k) => s + v * zj[k], 0)))

/** The relative squared-error distance `‖S − R‖_F / ‖S‖_F`. */
export function relativeError(s: readonly (readonly number[])[], r: readonly (readonly number[])[]): number {
  let num = 0
  let den = 0
  for (let i = 0; i < s.length; i++)
    for (let j = 0; j < s.length; j++) {
      num += (s[i][j] - r[i][j]) ** 2
      den += s[i][j] ** 2
    }
  return Math.sqrt(num / (den || 1))
}

/** Pair counts of sampled walks within a window, both directions, and their total `|D|`. */
export interface WalkCounts {
  readonly counts: number[][]
  readonly total: number
}

/**
 * The empirical counterpart of NetMF's matrix: `#(w, c) |D| / (#(w) #(c) b)`, the exponential of the shifted PMI of
 * walk co-occurrences (0 where a pair never co-occurred).
 */
export function empiricalWalkMatrix(walkCounts: WalkCounts, negatives = 1): number[][] {
  const { counts, total } = walkCounts
  const rows = counts.map((row) => row.reduce((s, v) => s + v, 0))
  return counts.map((row, i) =>
    row.map((v, j) => (rows[i] > 0 && rows[j] > 0 ? (v * total) / (rows[i] * rows[j] * negatives) : 0)),
  )
}

/** Columns standardised to mean 0 and variance 1. */
export function standardise(z: readonly (readonly number[])[]): number[][] {
  const n = z.length
  const d = z[0]?.length ?? 0
  const mean = Array.from({ length: d }, (_, c) => z.reduce((s, r) => s + r[c], 0) / n)
  const sd = Array.from({ length: d }, (_, c) => Math.sqrt(z.reduce((s, r) => s + (r[c] - mean[c]) ** 2, 0) / n) || 1)
  return z.map((r) => r.map((v, c) => (v - mean[c]) / sd[c]))
}

/**
 * A linear probe: logistic regression (ridge penalty `alpha`) on the rows of the labelled nodes, centred and divided
 * by one overall scale (so coordinates keep their relative sizes), scored by its accuracy on every other node. The
 * labels are two classes, 0 and 1.
 */
export function probeAccuracy(
  z: readonly (readonly number[])[],
  labels: readonly number[],
  labelled: readonly number[],
  alpha = 0.1,
): number {
  const n = z.length
  const d = z[0]?.length ?? 0
  const mean = Array.from({ length: d }, (_, c) => z.reduce((a, r) => a + r[c], 0) / n)
  const centred = z.map((r) => r.map((v, c) => v - mean[c]))
  const scale = Math.sqrt(centred.reduce((a, r) => a + r.reduce((b, v) => b + v * v, 0), 0) / n) || 1
  const s = centred.map((r) => r.map((v) => v / scale))
  const train = new Set(labelled)
  const test = labels.map((_, i) => i).filter((i) => !train.has(i))
  if (test.length === 0) return Number.NaN
  const model = linearModel({ family: 'binomial', alpha }).fit({
    x: labelled.map((i) => s[i]),
    y: labelled.map((i) => labels[i]),
  })
  const p = toFlat(model.predict(test.map((i) => s[i])))
  return test.filter((i, k) => (p[k] > 0.5 ? 1 : 0) === labels[i]).length / test.length
}

/**
 * Rotate, reflect and scale `z` onto `reference` (both `[n, 2]`) by Procrustes analysis, after centring and scaling
 * both to unit size. Embeddings are defined only up to such a map, so two must be aligned before they are compared.
 */
export function aligned(
  reference: readonly (readonly number[])[],
  z: readonly (readonly number[])[],
): { reference: number[][]; z: number[][]; disparity: number } {
  const r = procrustes(reference as number[][], z as number[][])
  return {
    reference: toArray(r.mtx1) as number[][],
    z: toArray(r.mtx2) as number[][],
    disparity: Number(toFlat(r.disparity)[0]),
  }
}
