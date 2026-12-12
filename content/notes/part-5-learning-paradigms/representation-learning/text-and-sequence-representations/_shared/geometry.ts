/**
 * Small read-outs of embeddings shared by the figures of this sub-chapter: a two-dimensional view by principal
 * components (omai-engine `pca`), cosine similarity, and the accuracy of a nearest-centroid probe.
 */

import { pca } from 'omai-engine/decomposition'
import { toArray } from 'omai-engine/tensor'

/** The first two principal components of the rows of `z` (`[n, 2]`). */
export function principalPlane(z: readonly (readonly number[])[]): number[][] {
  if (z.length < 3 || (z[0]?.length ?? 0) < 2) return z.map((r) => [r[0] ?? 0, r[1] ?? 0])
  const x = z.map((r) => [...r])
  return toArray(pca.with({ nComponents: 2 }).fit({ x }).transform(x)) as number[][]
}

/** Cosine similarity of two vectors (0 when either is zero). */
export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let ab = 0
  let aa = 0
  let bb = 0
  for (let i = 0; i < a.length; i++) {
    ab += (a[i] ?? 0) * (b[i] ?? 0)
    aa += (a[i] ?? 0) ** 2
    bb += (b[i] ?? 0) ** 2
  }
  return aa > 0 && bb > 0 ? ab / Math.sqrt(aa * bb) : 0
}

/** The mean cosine similarity over all pairs of different rows: near 0 for isotropic vectors, near 1 in a narrow cone. */
export function meanPairwiseCosine(z: readonly (readonly number[])[]): number {
  let s = 0
  let n = 0
  for (let i = 0; i < z.length; i++)
    for (let j = i + 1; j < z.length; j++) {
      s += cosine(z[i] as number[], z[j] as number[])
      n++
    }
  return n === 0 ? Number.NaN : s / n
}

/**
 * Leave-one-out accuracy of a nearest-centroid classifier on the rows of `z` with integer labels: each row is
 * assigned the label whose centroid (computed without that row) is nearest in Euclidean distance.
 */
export function nearestCentroidAccuracy(z: readonly (readonly number[])[], labels: readonly number[]): number {
  const d = z[0]?.length ?? 0
  const classes = [...new Set(labels)]
  const sums = new Map(classes.map((c) => [c, new Float64Array(d)]))
  const counts = new Map(classes.map((c) => [c, 0]))
  z.forEach((r, i) => {
    const s = sums.get(labels[i] as number) as Float64Array
    for (let j = 0; j < d; j++) s[j] = (s[j] ?? 0) + (r[j] ?? 0)
    counts.set(labels[i] as number, (counts.get(labels[i] as number) ?? 0) + 1)
  })
  let correct = 0
  z.forEach((r, i) => {
    let best = Number.NaN
    let bestDistance = Infinity
    for (const c of classes) {
      const own = c === labels[i]
      const n = (counts.get(c) ?? 0) - (own ? 1 : 0)
      if (n <= 0) continue
      const s = sums.get(c) as Float64Array
      let dist = 0
      for (let j = 0; j < d; j++) dist += ((r[j] ?? 0) - ((s[j] ?? 0) - (own ? (r[j] ?? 0) : 0)) / n) ** 2
      if (dist < bestDistance) {
        bestDistance = dist
        best = c
      }
    }
    if (best === labels[i]) correct++
  })
  return z.length === 0 ? Number.NaN : correct / z.length
}
