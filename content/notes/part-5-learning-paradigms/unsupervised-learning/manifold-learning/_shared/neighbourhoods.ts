/**
 * One point's neighbourhood as t-SNE and UMAP see it, for the figures that let a reader drag the point: a fixed
 * two-density data set, t-SNE's perplexity-calibrated conditional probabilities and UMAP's fuzzy memberships, both
 * from engine calls.
 */
import { conditionalProbabilities, fuzzySimplicialSet, neighbourEdges } from 'omai-engine/manifold'
import { keyFromPath, normal } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export type Point = [number, number]

/**
 * Two groups of 30 points in the plane: a dense one around (-2, 0) with standard deviation 0.3 and a sparse one around
 * (2.5, 0) with standard deviation 1.2.
 */
export function twoDensities(seed: number): { points: Point[]; group: number[] } {
  const e = toFlat(normal(keyFromPath(0, seed), [60, 2]))
  const points = Array.from({ length: 60 }, (_, i): Point => {
    const dense = i < 30
    const sd = dense ? 0.3 : 1.2
    return [(dense ? -2 : 2.5) + sd * e[2 * i], sd * e[2 * i + 1]]
  })
  return { points, group: points.map((_, i) => (i < 30 ? 0 : 1)) }
}

const dist = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1])

/**
 * t-SNE's view from a query point q: p(j | q) over the fixed points, with the bandwidth sigma found by the engine's
 * perplexity calibration, and the entropy of the distribution in bits.
 */
export function tsneView(points: readonly Point[], q: Point, perplexity: number) {
  const sq = points.map((p) => dist(p, q) ** 2)
  const { p, beta } = conditionalProbabilities([sq], perplexity, () => -1)
  const probs = p[0]
  const entropy = -probs.reduce((s, v) => s + (v > 0 ? v * Math.log2(v) : 0), 0)
  return { p: probs, sigma: Math.sqrt(1 / (2 * beta[0])), entropy, distances: sq.map(Math.sqrt) }
}

/**
 * UMAP's view from a query point q, appended to the fixed points as row n: its k - 1 nearest other points (umap-learn
 * counts the point itself among its k neighbours), rho (the distance to the nearest), sigma (from the engine's fuzzy
 * simplicial set), each neighbour's membership seen from q, w(j | q) = exp(-(d - rho) / sigma), the membership of q
 * seen from j, w(q | j) (zero unless q is among j's own neighbours), and their fuzzy union.
 */
export function umapView(points: readonly Point[], q: Point, k: number) {
  const rows = [...points, q].map((p) => [p[0], p[1]])
  const n = points.length
  const { weights, sigmas, rhos } = fuzzySimplicialSet(rows, k)
  const { indices, edges } = neighbourEdges(rows, k - 1)
  const lengthOf = new Map(edges.map(([i, j, d]): [number, number] => [i * (n + 1) + j, d]))
  const member = (i: number, j: number) => {
    const d = lengthOf.get(i * (n + 1) + j)
    return d === undefined ? 0 : Math.exp(-Math.max(0, d - rhos[i]) / sigmas[i])
  }
  const neighbours = indices[n].map((j) => ({
    j,
    distance: dist(points[j], q),
    forward: member(n, j),
    backward: member(j, n),
    union: weights[n][j],
  }))
  return { rho: rhos[n], sigma: sigmas[n], neighbours }
}
