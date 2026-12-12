/**
 * Checks on an agglomerative clustering that separate cluster structure from noise: merge-height jumps, cophenetic
 * correlation, the gap statistic with the same linkage on the reference data, and cluster-wise subsample stability
 * (Hennig 2007). omai's `gapStatistic` and `stabilityIndex` run k-means; these run the tree, so they are composed here
 * from omai's linkage and cut. Randomness comes in as a `uniform` function so the caller seeds it.
 */
import { copheneticCorrelation as linkageCopheneticCorrelation } from 'omai-engine/cluster'
import { agglomerate, cutK, type Linkage, type Merge } from '../_shared/agglomerate'
import { boundingBox, uniformInBox, type Rows } from '../_shared/tendency'

type Uniform = () => number

/** Ratio of the first merge height above a k-cluster cut to the last one below it. NaN when k is 1 or n. */
export function jumpRatio(merges: Merge[], k: number): number {
  const n = merges.length + 1
  if (k < 2 || k >= n) return NaN
  const below = merges[n - k - 1].height
  const above = merges[n - k].height
  return below > 0 ? above / below : Infinity
}

/** Pearson correlation between original (Euclidean) and cophenetic distances over all pairs (omai). */
export function copheneticCorrelation(x: Rows, merges: Merge[]): number {
  return linkageCopheneticCorrelation(
    x,
    merges.map((m) => [m.a, m.b, m.height, m.size]),
  )
}

/** Within-cluster sum of squares of a labelling. */
export function withinSS(x: Rows, labels: number[]): number {
  const d = x[0].length
  const sums = new Map<number, { n: number; s: number[]; ss: number }>()
  x.forEach((r, i) => {
    const g = sums.get(labels[i]) ?? { n: 0, s: new Array<number>(d).fill(0), ss: 0 }
    g.n++
    r.forEach((v, c) => {
      g.s[c] += v
      g.ss += v * v
    })
    sums.set(labels[i], g)
  })
  let w = 0
  for (const g of sums.values()) w += g.ss - g.s.reduce((a, v) => a + v * v, 0) / g.n
  return Math.max(w, 0)
}

/** Trees for B reference data sets drawn uniformly from the bounding box of x: the null of the gap statistic. */
export function referenceTrees(x: Rows, linkage: Linkage, B: number, u: Uniform): { x: Rows; merges: Merge[] }[] {
  const box = boundingBox(x)
  return Array.from({ length: B }, () => {
    const ref = uniformInBox(x.length, box, u)
    return { x: ref, merges: agglomerate(ref, linkage) }
  })
}

/** Gap(k) = mean over references of log W*ₖ − log Wₖ, with s = sd · √(1 + 1/B). */
export function gap(x: Rows, labels: number[], k: number, refs: { x: Rows; merges: Merge[] }[]) {
  const logs = refs.map((r) => Math.log(withinSS(r.x, cutK(r.x.length, r.merges, k))))
  const mean = logs.reduce((a, b) => a + b, 0) / logs.length
  const sd = Math.sqrt(logs.reduce((a, b) => a + (b - mean) ** 2, 0) / logs.length)
  return { gap: mean - Math.log(withinSS(x, labels)), s: sd * Math.sqrt(1 + 1 / logs.length) }
}

/** Trees for B subsamples of x without replacement, each a fraction `frac` of the points. */
export function subsampleTrees(
  x: Rows,
  linkage: Linkage,
  B: number,
  frac: number,
  u: Uniform,
): { idx: number[]; merges: Merge[] }[] {
  const n = x.length
  const m = Math.max(2, Math.round(frac * n))
  return Array.from({ length: B }, () => {
    // Partial Fisher–Yates shuffle: the first m entries are a uniform subsample.
    const order = Array.from({ length: n }, (_, i) => i)
    for (let i = 0; i < m; i++) {
      const j = i + Math.floor(u() * (n - i))
      ;[order[i], order[j]] = [order[j], order[i]]
    }
    const idx = order.slice(0, m).sort((a, b) => a - b)
    return {
      idx,
      merges: agglomerate(
        idx.map((i) => x[i]),
        linkage,
      ),
    }
  })
}

/**
 * Cluster-wise stability (Hennig 2007): for each cluster of the full-data cut, restricted to the points in a
 * subsample, the best Jaccard similarity with a cluster of the subsample's own k-cluster cut. Returns the mean over
 * clusters and subsamples, in [0, 1].
 */
export function stability(labels: number[], k: number, subs: { idx: number[]; merges: Merge[] }[]): number {
  let total = 0
  let count = 0
  for (const { idx, merges } of subs) {
    const sub = cutK(idx.length, merges, Math.min(k, idx.length))
    const orig = idx.map((i) => labels[i])
    const origSize = new Map<number, number>()
    const subSize = new Map<number, number>()
    const both = new Map<string, number>()
    orig.forEach((a, t) => {
      const b = sub[t]
      origSize.set(a, (origSize.get(a) ?? 0) + 1)
      subSize.set(b, (subSize.get(b) ?? 0) + 1)
      both.set(`${a},${b}`, (both.get(`${a},${b}`) ?? 0) + 1)
    })
    for (const [a, na] of origSize) {
      let best = 0
      for (const [b, nb] of subSize) {
        const inter = both.get(`${a},${b}`) ?? 0
        if (inter) best = Math.max(best, inter / (na + nb - inter))
      }
      total += best
      count++
    }
  }
  return count ? total / count : NaN
}
