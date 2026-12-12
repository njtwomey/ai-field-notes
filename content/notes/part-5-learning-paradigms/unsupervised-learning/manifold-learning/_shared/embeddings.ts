/**
 * One data set embedded by several manifold-learning methods, for the method map in the manifold-learning overview:
 * three samples with known true geometry, one call per method into the engine, and trustworthiness, continuity and the
 * kept-neighbour fraction read off a co-ranking matrix at any neighbourhood size.
 */
import { makeBlobs } from 'omai-engine/datasets'
import { pca } from 'omai-engine/decomposition'
import { isomap, locallyLinearEmbedding, pacmap, spectralEmbedding, tsne, umap } from 'omai-engine/manifold'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { swissRollSample } from './rolls'

export type MapDataId = 'roll' | 'clusters'

/** A sample, its true geometry and how to colour it. */
export interface MapSample {
  /** The rows given to the methods. */
  readonly x: number[][]
  /** The true geometry the embeddings are scored against: the unrolled sheet, or the rows themselves. */
  readonly truth: number[][]
  /** A two-dimensional view of the truth for the reference panel. */
  readonly view: number[][]
  /** Arc length along the roll, or the cluster index. */
  readonly colour: number[]
  /** Whether `colour` is a cluster index. */
  readonly labelled: boolean
}

/** Standard deviations of the three clusters, and their centres in the first two of ten coordinates. */
export const CLUSTER_SD = [0.5, 1, 2] as const
export const CLUSTER_CENTRES = [
  [0, 0],
  [10, 0],
  [0, 30],
] as const
const CLUSTER_DIM = 10

/**
 * n points of one of two data sets. The Swiss roll (noise 0.1) is scored against its unrolled coordinates (arc length,
 * height), an 89.4 by 21 rectangle. The clusters are three Gaussian blobs in ten dimensions with standard deviations
 * 0.5, 1 and 2, centred at 0, 10 e1 and 30 e2; they are scored against the rows themselves, and the reference panel
 * shows the first two coordinates, the plane of the centres.
 */
export function mapSample(data: MapDataId, n: number, seed: number): MapSample {
  if (data === 'clusters') {
    const centers = CLUSTER_CENTRES.map((c) => [...c, ...Array.from({ length: CLUSTER_DIM - 2 }, () => 0)])
    const g = makeBlobs(keyFromPath(1, seed), { centers, n, sd: [...CLUSTER_SD] })
    const x = toArray(g.data.x) as number[][]
    return { x, truth: x, view: x.map((r) => [r[0], r[1]]), colour: Array.from(toFlat(g.data.y)), labelled: true }
  }
  const s = swissRollSample(n, { noise: 0.1, seed })
  const truth = s.arc.map((a, i) => [a, s.height[i]])
  return { x: s.x, truth, view: truth, colour: s.arc, labelled: false }
}

export type MethodId = 'pca' | 'isomap' | 'lle' | 'eigenmaps' | 'tsne' | 'umap' | 'pacmap'

/** Settings shared by the methods. */
export interface EmbedSettings {
  /** Neighbours of every graph method (Isomap, LLE, Laplacian eigenmaps, UMAP, PaCMAP). */
  readonly k: number
  /** t-SNE gradient steps; the first half of them, at most 250, use early exaggeration. */
  readonly tsneIter: number
  /** UMAP epochs. */
  readonly umapEpochs: number
  /** The seed of every random choice the methods make. */
  readonly seed: number
}

const METHOD_INDEX: Record<MethodId, number> = { pca: 0, isomap: 1, lle: 2, eigenmaps: 3, tsne: 4, umap: 5, pacmap: 6 }

/**
 * The two-dimensional embedding of the rows by one engine method. t-SNE is Barnes-Hut with perplexity 30 from the PCA
 * start; UMAP starts from the spectral layout; Laplacian eigenmaps count the point itself among its neighbours as
 * scikit-learn does, so k others are k + 1 here. Throws when a graph method's neighbour graph is disconnected and the
 * method needs it connected (Isomap).
 */
export function embed(method: MethodId, x: number[][], s: EmbedSettings): number[][] {
  const key = keyFromPath(2, s.seed, METHOD_INDEX[method])
  switch (method) {
    case 'pca':
      return toArray(pca.with({ nComponents: 2 }).fit({ x }).transform(x)) as number[][]
    case 'isomap':
      return isomap({ nNeighbors: s.k }).fit({ x }).params.embedding
    case 'lle':
      return locallyLinearEmbedding({ nNeighbors: s.k }).fit({ x }).params.embedding
    case 'eigenmaps':
      return spectralEmbedding({ nNeighbors: s.k + 1 }).fit({ x }).params.embedding
    case 'tsne':
      return tsne
        .with({
          perplexity: 30,
          maxIter: s.tsneIter,
          exaggerationIter: Math.min(250, Math.round(s.tsneIter / 2)),
          method: 'barnes-hut',
        })
        .fit({ x }, { key }).params.embedding
    case 'umap':
      return umap.with({ nNeighbors: s.k, nEpochs: s.umapEpochs }).fit({ x }, { key }).params.embedding
    case 'pacmap':
      return pacmap.with({ nNeighbors: s.k }).fit({ x }, { key }).params.embedding
  }
}

/** Rank-based quality at one neighbourhood size. */
export interface RankQuality {
  readonly trustworthiness: number
  readonly continuity: number
  /** Q_NX(K): the mean fraction of each point's K nearest neighbours kept. */
  readonly kept: number
}

/**
 * Trustworthiness, continuity and Q_NX at neighbourhood size K, read off a co-ranking matrix q (q[a][b] counts the pairs
 * with true rank a + 1 and embedded rank b + 1, as the engine's `coRankingMatrix` returns). Intrusions sit where the
 * embedded rank is at most K and the true rank above it, each weighted by how far its true rank exceeds K; extrusions
 * are the transposed block. Stands in for an engine function that scores a co-ranking matrix at many K without
 * recomputing the ranks (`trustworthiness` and `continuity` take the points and rank them on every call).
 */
export function rankQuality(q: readonly (readonly number[])[], k: number): RankQuality {
  const n = q.length + 1
  let intrusion = 0
  let extrusion = 0
  let kept = 0
  for (let a = 0; a < n - 1; a++)
    for (let b = 0; b < n - 1; b++) {
      const v = q[a][b]
      if (!v) continue
      if (b < k && a >= k) intrusion += (a + 1 - k) * v
      if (a < k && b >= k) extrusion += (b + 1 - k) * v
      if (a < k && b < k) kept += v
    }
  const z = 2 / (n * k * (2 * n - 3 * k - 1))
  return { trustworthiness: 1 - z * intrusion, continuity: 1 - z * extrusion, kept: kept / (n * k) }
}
