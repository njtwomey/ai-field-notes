/**
 * The comparison behind the NetMF figure: DeepWalk's sampled walk statistics and trained dot products against the
 * closed-form matrix they converge to (Qiu et al. 2018), and the NetMF embedding of that matrix against the DeepWalk
 * embedding after Procrustes alignment. Composed from {@link netmfMatrix}, {@link empiricalWalkMatrix} and omai-engine
 * `netmf`, `pearson` and `procrustes`.
 */

import { netmf as netmfEmbedding } from 'omai-engine/embedding'
import { pearson } from 'omai-engine/stats'
import { toArray } from 'omai-engine/tensor'
import { aligned, empiricalWalkMatrix, netmfMatrix, type WalkCounts } from './graphs'

/** Entries of three matrices over the same node pairs, for a scatter against the closed form. */
export interface NetmfComparison {
  /** `log M` of the closed form, for the pairs the walks visited. */
  readonly closedSeen: number[]
  /** `log M̂` of the walk counts, for the same pairs. */
  readonly empirical: number[]
  /** `log M` of the closed form, for every pair with `M > 0`. */
  readonly closed: number[]
  /** The trained dot products `zᵀc` for the same pairs. */
  readonly dots: number[]
  /** Pairs with `M > 0` that no walk visited, and all pairs with `M > 0`. */
  readonly unseen: number
  readonly pairs: number
  /** Pearson correlations of `log M` with `log M̂` and with `zᵀc`. */
  readonly empiricalCorrelation: number
  readonly dotCorrelation: number
  /** The share of entries of `M` below 1, which NetMF's truncated logarithm sets to 0. */
  readonly truncated: number
}

/**
 * Compare DeepWalk's walks and vectors with NetMF's matrix for the same window `T` and number of negatives `b`.
 *
 * @param a - The adjacency matrix.
 * @param walks - The window co-occurrence counts of the walks.
 * @param vectors - The node vectors, `[n, d]`.
 * @param contexts - The context vectors, `[n, d]`.
 */
export function compareWithClosedForm(
  a: readonly (readonly number[])[],
  walks: WalkCounts,
  vectors: readonly (readonly number[])[],
  contexts: readonly (readonly number[])[],
  window: number,
  negatives: number,
): NetmfComparison {
  const m = netmfMatrix(a, window, negatives)
  const e = empiricalWalkMatrix(walks, negatives)
  const closedSeen: number[] = []
  const empirical: number[] = []
  const closed: number[] = []
  const dots: number[] = []
  let unseen = 0
  let below = 0
  const n = a.length
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      if (m[i][j] < 1) below++
      if (m[i][j] <= 0) continue
      const log = Math.log(m[i][j])
      closed.push(log)
      dots.push(vectors[i].reduce((s, v, k) => s + v * contexts[j][k], 0))
      if (e[i][j] > 0) {
        closedSeen.push(log)
        empirical.push(Math.log(e[i][j]))
      } else unseen++
    }
  const r = (x: number[], y: number[]) => (x.length > 2 ? pearson(x, y).statistic : Number.NaN)
  return {
    closedSeen,
    empirical,
    closed,
    dots,
    unseen,
    pairs: closed.length,
    empiricalCorrelation: r(closedSeen, empirical),
    dotCorrelation: r(closed, dots),
    truncated: below / (n * n),
  }
}

/**
 * The NetMF embedding (`U_d Σ_d^{1/2}` of the truncated logarithm of the closed-form matrix, with `d` the width of
 * `vectors`) and the DeepWalk vectors rotated, reflected and scaled onto it, both centred and scaled to unit size.
 */
export function alignedEmbeddings(
  a: readonly (readonly number[])[],
  vectors: readonly (readonly number[])[],
  window: number,
  negatives: number,
): { netmf: number[][]; deepWalk: number[][]; disparity: number } {
  const d = vectors[0]?.length ?? 2
  const netmf = toArray(
    netmfEmbedding(a as number[][], { window, negatives, dimension: Math.min(d, a.length) }).embedding,
  ) as number[][]
  const r = aligned(netmf, vectors)
  return { netmf: r.reference, deepWalk: r.z, disparity: r.disparity }
}
