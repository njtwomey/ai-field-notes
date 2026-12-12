import {
  averagePathLength,
  isolationForest,
  pathLength,
  type FittedIsolationForest,
  type IsolationTree,
} from 'omai-engine/anomaly'
import { makeBlobs } from 'omai-engine/datasets'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toArray, toFlat, type Value } from 'omai-engine/tensor'

export type Pt = [number, number]
export type Segment = { from: Pt; to: Pt }

/** Average leaf depth of a random binary tree with n leaves, c(n), from omai-engine. */
export const avgPathLength = averagePathLength

/** The rows of an engine data matrix [n, 2] as points. */
const rows = (x: Value): Pt[] => (toArray(x) as number[][]).map((r) => [r[0] ?? 0, r[1] ?? 0])

/** Two Gaussian clusters of different spread (makeBlobs) and a dozen points scattered uniformly over the plane. */
export function clusteredData(): Pt[] {
  const { data } = makeBlobs(keyFromPath(11, 0), {
    centers: [
      [0, 0],
      [4, 3],
    ],
    counts: [150, 130],
    sd: [0.6, 1],
    shuffle: false,
  })
  const g = new Generator(keyFromPath(11, 1))
  const scatter = Array.from({ length: 12 }, (): Pt => [-3 + 11 * item(g.uniform([])), -3 + 10 * item(g.uniform([]))])
  return [...rows(data.x), ...scatter]
}

export type Shape = 'blob' | 'blobs' | 'sine'

/**
 * The three data sets of Hariri, Kind and Brunner's comparison, 500 points each inside [−4, 4]²: one standard Gaussian
 * blob at the origin, two blobs of standard deviation 0.6 on the diagonal, and a noisy sine curve.
 */
export function shapeData(shape: Shape, seed: number): Pt[] {
  const key = keyFromPath(seed, 1)
  if (shape === 'blob') return rows(makeBlobs(key, { centers: [[0, 0]], counts: [500], sd: 1 }).data.x)
  if (shape === 'blobs') {
    const centers = [
      [-1.8, -1.8],
      [1.8, 1.8],
    ]
    return rows(makeBlobs(key, { centers, counts: [250, 250], sd: 0.6 }).data.x)
  }
  const g = new Generator(key)
  return Array.from({ length: 500 }, (): Pt => {
    const u = -3.5 + 7 * item(g.uniform([]))
    return [u, 1.6 * Math.sin(1.5 * u) + 0.25 * item(g.normal([]))]
  })
}

export type Forest = {
  fitted: FittedIsolationForest
  trees: IsolationTree[]
  /** The subsample size actually used, min(ψ, n). */
  psi: number
}

/**
 * An isolation forest fitted by omai-engine: `nTrees` trees, each on its own subsample of `psi` rows and stopped at
 * depth ⌈log₂ ψ⌉, with axis-parallel cuts or, when `extended`, cuts on random hyperplanes (Hariri et al.). A hyperplane
 * that misses every row is kept, as in Hariri's reference code: its empty side is a leaf of size 0.
 */
export function fitForest(x: Pt[], o: { nTrees: number; psi: number; seed: number; extended: boolean }): Forest {
  const model = isolationForest({ nEstimators: o.nTrees, maxSamples: o.psi, extended: o.extended })
  const fitted = model.fit({ x }, { explain: false, key: keyFromPath(o.seed, 0) })
  return { fitted, trees: fitted.params.trees, psi: fitted.params.maxSamples }
}

/** The anomaly score s = 2^(−E[h]/c(ψ)) on a grid, one row per y value (row 0 at the bottom, as heatmap expects). */
export function scoreGrid(f: Forest, gx: readonly number[], gy: readonly number[]): number[][] {
  const s = toFlat(f.fitted.scoreSamples(gy.flatMap((y) => gx.map((x) => [x, y]))))
  return gy.map((_, j) => s.slice(j * gx.length, (j + 1) * gx.length))
}

/** A point's mean path length over the trees and its anomaly score. */
export function probeScore(f: Forest, p: Pt): { meanPath: number; score: number } {
  const meanPath = f.trees.reduce((s, t) => s + pathLength(t, p), 0) / Math.max(1, f.trees.length)
  return { meanPath, score: toFlat(f.fitted.scoreSamples([p]))[0] ?? 0.5 }
}

/** Split a convex polygon by the line n·x = τ into the parts n·x < τ and n·x ≥ τ, with the chord between them. */
function splitPolygon(poly: Pt[], n: readonly number[], tau: number): { left: Pt[]; right: Pt[]; cut: Pt[] } {
  const n0 = n[0] ?? 0
  const n1 = n[1] ?? 0
  const side = (p: Pt) => n0 * p[0] + n1 * p[1] - tau
  const left: Pt[] = []
  const right: Pt[] = []
  const cut: Pt[] = []
  poly.forEach((a, i) => {
    const b = poly[(i + 1) % poly.length] ?? a
    const fa = side(a)
    const fb = side(b)
    if (fa < 0) left.push(a)
    else right.push(a)
    if (fa < 0 !== fb < 0) {
      const t = fa / (fa - fb)
      const p: Pt = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
      left.push(p)
      right.push(p)
      cut.push(p)
    }
  })
  return { left, right, cut }
}

/**
 * The splits of an isolation tree as chords across the regions they cut, from the root down. The root covers the
 * convex polygon `region`; an axis-parallel split on x₁ draws a vertical chord, on x₂ a horizontal one, and a hyperplane
 * split a chord of any slope.
 */
export function treeCuts(tree: IsolationTree, region: Pt[]): Segment[] {
  const cuts: Segment[] = []
  const visit = (id: number, poly: Pt[]) => {
    const node = tree[id]
    if (node === undefined || node.leaf || poly.length < 3) return
    const normal = node.normal ?? (node.feature === 0 ? [1, 0] : [0, 1])
    const { left, right, cut } = splitPolygon(poly, normal, node.threshold)
    const [a, b] = cut
    if (a !== undefined && b !== undefined) cuts.push({ from: a, to: b })
    visit(node.left, left)
    visit(node.right, right)
  }
  visit(0, region)
  return cuts
}

/** Segments as one polyline with NaN breaks, for a single `lines` layer. */
export function cutPolyline(cuts: Segment[]): { x: number[]; y: number[] } {
  return {
    x: cuts.flatMap((s) => [s.from[0], s.to[0], Number.NaN]),
    y: cuts.flatMap((s) => [s.from[1], s.to[1], Number.NaN]),
  }
}
