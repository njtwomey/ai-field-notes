/**
 * The study behind `CoRanking`, run in the site's stage worker: 240 points of a Swiss roll or of three blobs, embedded by
 * one engine method, the co-ranking matrix of data ranks against embedding ranks (binned for display), and
 * trustworthiness, continuity and the fraction of neighbours kept at every K from 1 to `kMax`.
 */
import { makeBlobs, swissRollEmbedding } from 'omai-engine/datasets'
import { coRankingMatrix } from 'omai-engine/manifold'
import { keyFromPath, uniform } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { embed, rankQuality, type MethodId, type RankQuality } from '../_shared/embeddings'

export type CoRankingData = 'swiss-roll' | 'blobs'
export type CoRankingMethod = Extract<MethodId, 'pca' | 'isomap' | 'eigenmaps' | 'tsne' | 'umap'>

/** What the stage is given. */
export interface CoRankingInput {
  readonly data: CoRankingData
  readonly method: CoRankingMethod
  readonly n: number
  /** Ranks per display bin of the co-ranking matrix. */
  readonly bin: number
  readonly kMax: number
}

/**
 * The binned matrix as log10(1 + count), the bin centres, and the measures for K = 1 .. kMax; empty with an error when
 * the method cannot embed the data (Isomap on a disconnected neighbour graph).
 */
export interface CoRankingResult {
  readonly input: CoRankingInput
  readonly error?: string
  readonly z: number[][]
  readonly centres: number[]
  readonly curves: RankQuality[]
}

/**
 * n points: a Swiss roll without noise (t uniform on [1.5 pi, 4.5 pi], height uniform on [0, 10]) or three Gaussian
 * blobs in three dimensions centred at 0, 4 e1 and 8 e2 + 2 e3 with standard deviations 0.6, 1.2 and 0.6.
 */
export function coRankingSample(data: CoRankingData, n: number): number[][] {
  if (data === 'blobs') {
    const third = Math.floor(n / 3)
    const g = makeBlobs(keyFromPath(3, 1), {
      centers: [
        [0, 0, 0],
        [4, 0, 0],
        [0, 8, 2],
      ],
      counts: [n - 2 * third, third, third],
      sd: [0.6, 1.2, 0.6],
    })
    return toArray(g.data.x) as number[][]
  }
  const t = Array.from(toFlat(uniform(keyFromPath(3, 0, 0), [n])), (u) => 1.5 * Math.PI * (1 + 2 * u))
  const h = Array.from(toFlat(uniform(keyFromPath(3, 0, 1), [n])), (u) => 10 * u)
  return toArray(swissRollEmbedding(t, h)) as number[][]
}

/**
 * Embed with one method (Isomap and Laplacian eigenmaps on 6 neighbours, UMAP on 10, t-SNE at perplexity 30 for 500
 * steps) and read the co-ranking matrix.
 */
export function coRanking(input: CoRankingInput, progress: (fraction: number) => void): CoRankingResult {
  const { data, method, n, bin, kMax } = input
  const x = coRankingSample(data, n)
  let y: number[][]
  try {
    y = embed(method, x, { k: method === 'umap' ? 10 : 6, tsneIter: 500, umapEpochs: 200, seed: 1 })
  } catch (e) {
    return { input, error: e instanceof Error ? e.message : String(e), z: [], centres: [], curves: [] }
  }
  progress(0.7)
  const q = coRankingMatrix(x, y)
  const bins = Math.ceil((n - 1) / bin)
  const z = Array.from({ length: bins }, (_, a) =>
    Array.from({ length: bins }, (_, b) => {
      let s = 0
      for (let i = a * bin; i < Math.min((a + 1) * bin, n - 1); i++)
        for (let j = b * bin; j < Math.min((b + 1) * bin, n - 1); j++) s += q[i][j]
      return Math.log10(1 + s)
    }),
  )
  const curves = Array.from({ length: kMax }, (_, i) => rankQuality(q, i + 1))
  return { input, z, centres: Array.from({ length: bins }, (_, b) => b * bin + bin / 2), curves }
}
