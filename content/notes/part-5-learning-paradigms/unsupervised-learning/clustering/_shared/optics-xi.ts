/**
 * The ξ (xi) method of OPTICS (Ankerst et al. 1999, with scikit-learn's corrections in `cluster_optics_xi`): clusters
 * read off a reachability plot as intervals that start in a steep downward area and end in a steep upward area. It
 * stands in for the extraction that omai's `optics` estimator marks as TODO (sketched in OMAI_ENGINE_GAPS.md under
 * clustering-2); the ordering itself comes from omai's `opticsOrdering`.
 */
import type { OpticsOrdering } from 'omai-engine/cluster'
import { makeBlobs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/**
 * The figure's data: a broad blob of 100 points (sd 1), two tight blobs of 50 (sd 0.3) side by side, and a blob of 60
 * (sd 0.5), so the reachability plot has valleys of different depths and one valley inside another.
 */
export function nestedBlobs(seed: number): { x: number[][]; truth: number[] } {
  const { data } = makeBlobs(keyFromPath(0, seed), {
    centers: [
      [0, 0],
      [5.5, 0],
      [7.3, 0],
      [3, 5],
    ],
    sd: [1.0, 0.3, 0.3, 0.5],
    counts: [100, 50, 50, 60],
    shuffle: false,
  })
  return { x: toArray(data.x) as number[][], truth: Array.from(toFlat(data.y), Number) }
}

/** A steep area of the reachability plot: positions `start` to `end` in the ordering, inclusive. */
export interface SteepArea {
  readonly start: number
  readonly end: number
  readonly direction: 'down' | 'up'
}

/** A cluster as an interval of positions in the ordering, inclusive. */
export interface XiCluster {
  readonly start: number
  readonly end: number
}

/** What `opticsXi` returns: the steep areas found, every cluster (nested ones included) and the leaf labels by row. */
export interface XiResult {
  readonly steep: SteepArea[]
  readonly clusters: XiCluster[]
  /** The innermost cluster of each row, numbered in the order the clusters were found; -1 for noise. */
  readonly labels: number[]
}

/** Whether position i of the plot is steep downward, steep upward, downward or upward (`r` ends with Infinity). */
function slopes(r: readonly number[], xi: number) {
  const keep = 1 - xi
  const n = r.length - 1
  const steepUp: boolean[] = []
  const steepDown: boolean[] = []
  const down: boolean[] = []
  const up: boolean[] = []
  for (let i = 0; i < n; i++) {
    // NaN (Infinity over Infinity) fails every comparison, as in NumPy.
    const ratio = r[i] / r[i + 1]
    steepUp.push(ratio <= keep)
    steepDown.push(ratio >= 1 / keep)
    down.push(ratio > 1)
    up.push(ratio < 1)
  }
  return { steepUp, steepDown, down, up }
}

/**
 * The end of a steep area that starts at `start`: it runs on through steep points, and through at most `minSamples`
 * consecutive points that are neither steep nor turn back the other way.
 */
export function extendRegion(
  steep: readonly boolean[],
  backward: readonly boolean[],
  start: number,
  minSamples: number,
) {
  let flat = 0
  let end = start
  for (let i = start; i < steep.length; i++) {
    if (steep[i]) {
      flat = 0
      end = i
    } else if (!backward[i]) {
      flat += 1
      if (flat > minSamples) break
    } else return end
  }
  return end
}

type Down = { start: number; end: number; mib: number }

/** Drop the steep downward areas whose start lies below the maximum in between, and raise the others' maximum. */
function filterDown(areas: Down[], mib: number, keep: number, r: readonly number[]): Down[] {
  if (!Number.isFinite(mib)) return []
  const kept = areas.filter((a) => mib <= r[a.start] * keep)
  for (const a of kept) a.mib = Math.max(a.mib, mib)
  return kept
}

/** Shrink a cluster from the right until its last point's predecessor lies inside it (scikit-learn's correction). */
function correctPredecessor(
  r: readonly number[],
  pred: readonly number[],
  order: readonly number[],
  s: number,
  e: number,
) {
  while (s < e) {
    if (r[s] > r[e]) return [s, e] as const
    const p = pred[e]
    for (let i = s; i < e; i++) if (p === order[i]) return [s, e] as const
    e -= 1
  }
  return null
}

/**
 * Clusters of an OPTICS ordering by the ξ method. A point of the plot is steep downward when the next bar is at most
 * 1 - ξ times it, steep upward when it is at most 1 - ξ times the next. A cluster runs from a steep downward area to a
 * later steep upward area whose ends lie at about the same height, with no higher bar in between than the start
 * allows, and with at least `minClusterSize` points.
 *
 * @param o - The ordering from omai's `opticsOrdering`.
 * @param xi - The steepness, in (0, 1).
 * @param minSamples - The `minSamples` of the ordering (also bounds the flat run inside a steep area).
 * @param minClusterSize - The fewest points in a cluster (default `minSamples`).
 */
export function opticsXi(o: OpticsOrdering, xi: number, minSamples: number, minClusterSize = minSamples): XiResult {
  const order = o.ordering
  const r = [...order.map((p) => o.reachability[p]), Infinity]
  const pred = order.map((p) => o.predecessor[p])
  const keep = 1 - xi
  const { steepUp, steepDown, down, up } = slopes(r, xi)
  const steep: SteepArea[] = []
  const clusters: XiCluster[] = []
  let areas: Down[] = []
  let index = 0
  let mib = 0
  for (let s = 0; s < steepUp.length; s++) {
    if (!(steepUp[s] || steepDown[s]) || s < index) continue
    for (let i = index; i <= s; i++) mib = Math.max(mib, r[i])
    if (steepDown[s]) {
      areas = filterDown(areas, mib, keep, r)
      const end = extendRegion(steepDown, up, s, minSamples)
      areas.push({ start: s, end, mib: 0 })
      steep.push({ start: s, end, direction: 'down' })
      index = end + 1
      mib = r[index]
    } else {
      areas = filterDown(areas, mib, keep, r)
      const uStart = s
      const uEnd = extendRegion(steepUp, down, s, minSamples)
      steep.push({ start: uStart, end: uEnd, direction: 'up' })
      index = uEnd + 1
      mib = r[index]
      const found: XiCluster[] = []
      for (const d of areas) {
        let cs = d.start
        let ce = uEnd
        if (r[ce + 1] * keep < d.mib) continue
        const dMax = r[d.start]
        if (dMax * keep >= r[ce + 1]) {
          while (r[cs + 1] > r[ce + 1] && cs < d.end) cs += 1
        } else if (r[ce + 1] * keep >= dMax) {
          while (r[ce - 1] > dMax && ce > uStart) ce -= 1
        }
        const c = correctPredecessor(r, pred, order, cs, ce)
        if (c === null) continue
        ;[cs, ce] = c
        if (ce - cs + 1 < minClusterSize) continue
        if (cs > d.end) continue
        if (ce < uStart) continue
        found.push({ start: cs, end: ce })
      }
      clusters.push(...found.reverse())
    }
  }
  // Leaf labels: each cluster, smallest first, claims its interval if no earlier cluster holds any of it.
  const byPosition = new Array<number>(order.length).fill(-1)
  let label = 0
  for (const c of clusters) {
    let free = true
    for (let i = c.start; i <= c.end; i++) if (byPosition[i] !== -1) free = false
    if (!free) continue
    for (let i = c.start; i <= c.end; i++) byPosition[i] = label
    label += 1
  }
  const labels = new Array<number>(order.length).fill(-1)
  order.forEach((p, i) => (labels[p] = byPosition[i]))
  return { steep, clusters, labels }
}
