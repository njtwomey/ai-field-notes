/**
 * Distance-matched splitters for spatial cross-validation, after the R package CAST: nearest neighbour distance
 * matching leave-one-out (NNDM LOO; Milà et al., 2022, Algorithm 1, as `CAST::nndm`) and k-fold nearest neighbour
 * distance matching (kNNDM; Linnenbrink et al., 2024, as `CAST::knndm` with hierarchical clustering). Both choose
 * training sets so that the distances from each test point to its nearest training point, G*_j, follow the distances
 * from the prediction points to their nearest sample, G_ij.
 *
 * They stand in for missing engine functions (OMAI_ENGINE_GAPS.md LM-5: `nndmLeaveOneOut` and `knndm` splitters in
 * omai-engine/learn/model-selection). The distances, the empirical cdf, the one-sided Kolmogorov–Smirnov test, Ward's
 * linkage and its cut, the principal axis, the Wasserstein distance and the permutation are omai-engine's; the loops
 * here are only the two matching procedures. Each returns its splits as [train, test] index lists for
 * `fromIndexPairs`.
 */
import { cutTree, linkageMatrix } from 'omai-engine/cluster'
import { pca } from 'omai-engine/decomposition'
import { distanceMatrix } from 'omai-engine/distances'
import { cdist } from 'omai-engine/numerics/geometry'
import { permutation, type Key } from 'omai-engine/random'
import { ecdf } from 'omai-engine/stats'
import { ks2samp, wassersteinDistance } from 'omai-engine/stats/tests'
import { toFlat } from 'omai-engine/tensor'

/** One split: the training rows and the test rows, ascending. */
export type IndexPair = readonly [train: number[], test: number[]]

/** G_ij: the distance from each prediction point to its nearest sample. */
function predictionDistances(coords: readonly number[][], area: readonly number[][]): Float64Array {
  const d = toFlat(cdist(area, coords))
  const n = coords.length
  return Float64Array.from({ length: area.length }, (_, i) => {
    let best = Infinity
    for (let j = 0; j < n; j++) best = Math.min(best, d[i * n + j])
    return best
  })
}

/** G*_j under a fold assignment: each row's distance to its nearest row in another fold. */
function foldDistances(D: Float64Array, n: number, fold: ArrayLike<number>): Float64Array {
  return Float64Array.from({ length: n }, (_, i) => {
    let best = Infinity
    for (let j = 0; j < n; j++) if (fold[j] !== fold[i]) best = Math.min(best, D[i * n + j])
    return best
  })
}

/**
 * NNDM leave-one-out: leave-one-out whose training sets drop the neighbours of each test row until G*_j matches G_ij
 * up to the distance `phi`. Walking up the distances from the smallest, at distance r with test row j: when
 * (#{G*_j ≤ r} − 1)/n ≥ Ĝ_ij(r) and row j still trains on more than `minTrain` of the rows, j's neighbours at distance r
 * leave its training set and G*_j is updated; otherwise the walk moves to the next distance.
 *
 * @param coords The n sample coordinates.
 * @param area Points of the prediction area.
 * @param options `phi`: the matching range (default the largest distance, plus 1e-9); `minTrain`: the least share of
 *   the rows a training set keeps (default 0.5).
 * @returns n splits, split i testing row i.
 */
export function nndmLeaveOneOut(
  coords: readonly number[][],
  area: readonly number[][],
  { phi, minTrain = 0.5 }: { phi?: number; minTrain?: number } = {},
): IndexPair[] {
  const n = coords.length
  const gij = predictionDistances(coords, area)
  const D = Float64Array.from(distanceMatrix(coords).data)
  for (let i = 0; i < n; i++) D[i * n + i] = NaN
  const rowMin = (i: number) => {
    let best = Infinity
    for (let j = 0; j < n; j++) if (D[i * n + j] < best) best = D[i * n + j]
    return best
  }
  let largest = 0
  for (const v of gij) largest = Math.max(largest, v)
  for (const v of D) if (v > largest) largest = v
  const range = phi ?? largest + 1e-9
  const cdfGij = ecdf(gij)
  const below = (r: number) => toFlat(cdfGij.evaluate([r]))[0]
  const gStar = Float64Array.from({ length: n }, (_, i) => rowMin(i))
  const first = (r: number) => gStar.findIndex((v) => v === r)
  const atDistance = (j: number, r: number) => {
    const out: number[] = []
    for (let k = 0; k < n; k++) if (D[j * n + k] === r) out.push(k)
    return out
  }
  const nextAbove = (r: number, inclusive: boolean) => {
    let best = Infinity
    for (const v of gStar) if ((inclusive ? v >= r : v > r) && v < best) best = v
    return best
  }
  let rmin = Math.min(...gStar)
  let jmin = first(rmin)
  let kmin = atDistance(jmin, rmin)
  while (rmin <= range) {
    let atOrBelow = 0
    let above = 0
    for (const v of gStar) {
      if (v <= rmin) atOrBelow++
      else above++
    }
    let training = 0
    for (let k = 0; k < n; k++) if (!Number.isNaN(D[jmin * n + k])) training++
    if ((atOrBelow - 1) / n >= below(rmin) && training / n > minTrain) {
      for (const k of kmin) D[jmin * n + k] = NaN
      gStar[jmin] = rowMin(jmin)
      rmin = nextAbove(rmin, true)
    } else if (above === 0) {
      break
    } else {
      rmin = nextAbove(rmin, false)
    }
    if (!Number.isFinite(rmin)) break
    jmin = first(rmin)
    kmin = atDistance(jmin, rmin)
  }
  return Array.from({ length: n }, (_, i): IndexPair => {
    const train: number[] = []
    for (let k = 0; k < n; k++) if (!Number.isNaN(D[i * n + k])) train.push(k)
    return [train, [i]]
  })
}

/** The first principal axis of the points with its sign fixed (largest entry, in absolute value, positive). */
function principalAxis(coords: readonly number[][]): { centre: number[]; axis: number[] } {
  const { mean, components } = pca.with({ nComponents: 1 }).fit({ x: coords }).params
  const axis = [...(components[0] ?? [])]
  let top = 0
  for (let j = 1; j < axis.length; j++) if (Math.abs(axis[j]) > Math.abs(axis[top])) top = j
  return { centre: [...mean], axis: axis[top] < 0 ? axis.map((v) => -v) : axis }
}

/**
 * kNNDM: k folds chosen so that G*_j matches G_ij. When a one-sided Kolmogorov–Smirnov test does not find G_j below
 * G_ij (p ≥ 0.05), the folds are random (a permutation from `key`). Otherwise the rows are clustered by Ward's
 * method; for each number of clusters q on a log grid from k to n − 2, the clusters are ordered along the first
 * principal axis, clusters of at least n/k rows become folds of their own and the others are dealt round-robin to the
 * remaining folds; among the assignments whose largest fold holds at most `maxp` of the rows, the one with the
 * smallest Wasserstein distance W₁(G*_j, G_ij) is kept.
 *
 * @param coords The n sample coordinates.
 * @param area Points of the prediction area.
 * @param options `k` folds, the largest fold share `maxp`, the `gridSize` of cluster counts and the `key` of the
 *   random fallback.
 * @returns The non-empty folds as splits.
 */
export function knndm(
  coords: readonly number[][],
  area: readonly number[][],
  { k = 10, maxp = 0.5, gridSize = 100, key }: { k?: number; maxp?: number; gridSize?: number; key: Key },
): IndexPair[] {
  const n = coords.length
  const d = coords[0]?.length ?? 0
  const gij = predictionDistances(coords, area)
  const D = Float64Array.from(distanceMatrix(coords).data)
  const gj = foldDistances(
    D,
    n,
    Array.from({ length: n }, (_, i) => i),
  )
  let fold: number[]
  if (ks2samp(gj, gij, { alternative: 'greater' }).pValue >= 0.05) {
    const deck = Array.from({ length: k * Math.ceil(n / k) }, (_, i) => i % k)
    const order = toFlat(permutation(key, deck.length))
    fold = Array.from({ length: n }, (_, i) => deck[order[i]])
  } else {
    const merges = linkageMatrix(coords, 'ward')
    const { centre, axis } = principalAxis(coords)
    const grid: number[] = []
    for (let g = 0; g < gridSize; g++) {
      const q = Math.round(
        Math.exp(Math.log(k) + (gridSize > 1 ? (g * (Math.log(n - 2) - Math.log(k))) / (gridSize - 1) : 0)),
      )
      if (!grid.includes(q)) grid.push(q)
    }
    let best: { fold: number[]; W: number } | undefined
    for (const q of grid) {
      const cluster = cutTree(merges, n, { nClusters: q })
      const count = new Float64Array(q)
      const sum = new Float64Array(q * d)
      for (let i = 0; i < n; i++) {
        count[cluster[i]]++
        for (let j = 0; j < d; j++) sum[cluster[i] * d + j] += coords[i][j]
      }
      const projection = Float64Array.from({ length: q }, (_, c) => {
        let s = 0
        for (let j = 0; j < d; j++) s += (sum[c * d + j] / count[c] - centre[j]) * axis[j]
        return s
      })
      const order = Array.from({ length: q }, (_, c) => c).sort((a, b) => projection[a] - projection[b])
      // Large clusters keep a fold each; the others are dealt round-robin to the remaining folds.
      const label = new Int32Array(q).fill(-1)
      let next = 0
      for (const c of order) if (count[c] >= n / k) label[c] = next++
      const free = Array.from({ length: k - next }, (_, f) => next + f)
      let dealt = 0
      for (const c of order) if (label[c] < 0) label[c] = free[dealt++ % free.length]
      const candidate = cluster.map((c) => label[c])
      const sizes = new Float64Array(k)
      for (const f of candidate) sizes[f]++
      if (Math.max(...sizes) / n > maxp) continue
      const W = wassersteinDistance(foldDistances(D, n, candidate), gij)
      if (!best || W < best.W) best = { fold: candidate, W }
    }
    if (!best) throw new Error(`knndm: no assignment keeps every fold within maxp = ${maxp}`)
    fold = best.fold
  }
  const splits: IndexPair[] = []
  for (let f = 0; f < k; f++) {
    const test: number[] = []
    const train: number[] = []
    for (let i = 0; i < n; i++) (fold[i] === f ? test : train).push(i)
    if (test.length > 0) splits.push([train, test])
  }
  return splits
}
