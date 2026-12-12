/**
 * Monotone constraints in gradient boosting, composed on omai, standing in for a missing engine option (see
 * OMAI_ENGINE_GAPS.md, trees-and-ensembles-3). Each round fits a regression tree to the residuals of squared error,
 * grown as XGBoost and LightGBM grow constrained trees: a split on a constrained feature is kept only if its child values
 * are in the required order, the midpoint of the two child values becomes a bound passed to every descendant, and every
 * leaf value is clipped into its bounds. The rounds are assembled into the engine's gradient-boosting parameters and
 * revived as an engine model (`gradientBoostingRegressor().revive`), so prediction and the partial dependence
 * (`partialDependence`) are the engine's.
 */
import { gradientBoostingRegressor, type GradientBoostingParams } from 'omai-engine/ensembles'
import { partialDependence } from 'omai-engine/explain'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import type { FittedTree } from 'omai-engine/trees'

/** +1: non-decreasing in the feature; -1: non-increasing; 0: free. */
export type Monotone = -1 | 0 | 1

type Node = {
  feature: number
  threshold: number
  left: number
  right: number
  value: number
  n: number
  sse: number
}

/** Mean and sum of squared deviations of r over some rows. */
function moments(rows: readonly number[], r: Float64Array): { mean: number; sse: number } {
  let s = 0
  let ss = 0
  for (const i of rows) {
    s += r[i]
    ss += r[i] * r[i]
  }
  const n = rows.length
  const mean = n > 0 ? s / n : 0
  return { mean, sse: ss - n * mean * mean }
}

const clip = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

/** A data matrix as one row-major array. */
export type Rows = { readonly data: Float64Array; readonly n: number; readonly d: number }

/**
 * One regression tree on residuals r over some rows, with a monotone constraint per feature: exact split search over the
 * midpoints of distinct values, the order check on the clipped child values, and the bounds passed down from each
 * constrained split. Returns the tree in the engine's array layout and the leaf of every row of m.
 */
export function monotoneTree(
  m: Rows,
  r: Float64Array,
  rows: readonly number[],
  constraints: readonly Monotone[],
  maxDepth: number,
  minLeaf: number,
): { tree: FittedTree; leafOf: Int32Array } {
  const { d } = m
  const nodes: Node[] = []
  const leafOf = new Int32Array(m.n).fill(-1)
  const grow = (here: number[], depth: number, lo: number, hi: number): number => {
    const id = nodes.length
    const own = moments(here, r)
    const node: Node = {
      feature: -2,
      threshold: -2,
      left: -1,
      right: -1,
      value: clip(own.mean, lo, hi),
      n: here.length,
      sse: own.sse,
    }
    nodes.push(node)
    let best:
      { j: number; t: number; gain: number; wl: number; wr: number; left: number[]; right: number[] } | undefined
    if (depth < maxDepth && here.length >= 2 * minLeaf) {
      for (let j = 0; j < d; j++) {
        const c = constraints[j] ?? 0
        const sorted = [...here].sort((a, b) => m.data[a * d + j] - m.data[b * d + j])
        let st = 0
        let sst = 0
        for (const i of sorted) {
          st += r[i]
          sst += r[i] * r[i]
        }
        let sl = 0
        let ssl = 0
        for (let k = 0; k < sorted.length - 1; k++) {
          sl += r[sorted[k]]
          ssl += r[sorted[k]] * r[sorted[k]]
          const nl = k + 1
          const nr = sorted.length - nl
          const a = m.data[sorted[k] * d + j]
          const b = m.data[sorted[k + 1] * d + j]
          if (a === b || nl < minLeaf || nr < minLeaf) continue
          const wl = clip(sl / nl, lo, hi)
          const wr = clip((st - sl) / nr, lo, hi)
          if ((c > 0 && wl > wr) || (c < 0 && wl < wr)) continue
          // Decrease in squared error with the clipped child values in place of the child means.
          const sseL = ssl - 2 * wl * sl + nl * wl * wl
          const sseR = sst - ssl - 2 * wr * (st - sl) + nr * wr * wr
          const gain = own.sse - sseL - sseR
          if (gain > 1e-12 && (best === undefined || gain > best.gain)) {
            best = { j, t: (a + b) / 2, gain, wl, wr, left: sorted.slice(0, nl), right: sorted.slice(nl) }
          }
        }
      }
    }
    if (best === undefined) {
      for (const i of here) leafOf[i] = id
      return id
    }
    const c = constraints[best.j] ?? 0
    const mid = (best.wl + best.wr) / 2
    const bounds =
      c > 0
        ? [lo, Math.min(hi, mid), Math.max(lo, mid), hi]
        : c < 0
          ? [Math.max(lo, mid), hi, lo, Math.min(hi, mid)]
          : [lo, hi, lo, hi]
    node.feature = best.j
    node.threshold = best.t
    node.left = grow(best.left, depth + 1, bounds[0], bounds[1])
    node.right = grow(best.right, depth + 1, bounds[2], bounds[3])
    return id
  }
  grow([...rows], 0, -Infinity, Infinity)
  for (let i = 0; i < m.n; i++) {
    if (leafOf[i] >= 0) continue
    let k = 0
    while (nodes[k].left >= 0)
      k = m.data[i * d + nodes[k].feature] <= nodes[k].threshold ? nodes[k].left : nodes[k].right
    leafOf[i] = k
  }
  const tree: FittedTree = {
    task: 'regression',
    classes: [],
    nFeatures: d,
    feature: nodes.map((q) => q.feature),
    threshold: nodes.map((q) => q.threshold),
    left: nodes.map((q) => q.left),
    right: nodes.map((q) => q.right),
    value: nodes.map((q) => [q.value]),
    impurity: nodes.map((q) => (q.n > 0 ? q.sse / q.n : 0)),
    nSamples: nodes.map((q) => q.n),
    weightedNSamples: nodes.map((q) => q.n),
    missingLeft: nodes.map(() => true),
    categories: nodes.map(() => []),
  }
  return { tree, leafOf }
}

export type BoostOptions = { rounds: number; depth: number; rate: number; minLeaf: number }

/**
 * Gradient boosting with squared error and a monotone constraint per feature: F_0 is the mean of y, and each round adds
 * ν times a constrained tree fitted to the residuals y − F. Returns the engine model revived from the trees.
 */
export function monotoneBoosting(
  x: readonly (readonly number[])[],
  y: readonly number[],
  constraints: readonly Monotone[],
  { rounds, depth, rate, minLeaf }: BoostOptions,
) {
  const n = y.length
  const d = x[0]?.length ?? 0
  const m: Rows = { data: Float64Array.from(x.flat()), n, d }
  const init = y.reduce((a, v) => a + v, 0) / n
  const f = new Float64Array(n).fill(init)
  const r = new Float64Array(n)
  const all = Array.from({ length: n }, (_, i) => i)
  const stages: FittedTree[][] = []
  for (let s = 0; s < rounds; s++) {
    for (let i = 0; i < n; i++) r[i] = y[i] - f[i]
    const { tree, leafOf } = monotoneTree(m, r, all, constraints, depth, minLeaf)
    for (let i = 0; i < n; i++) f[i] += rate * tree.value[leafOf[i]][0]
    stages.push([tree])
  }
  const params: GradientBoostingParams = {
    init: [init],
    stages,
    learningRate: rate,
    loss: 'squared_error',
    classes: [],
    nFeatures: d,
  }
  return gradientBoostingRegressor({ nEstimators: rounds, maxDepth: depth, learningRate: rate }).revive(params)
}

// ---------------------------------------------------------------------------------------------------- the study

/** Price range of the synthetic demand data. */
export const PRICE_RANGE: [number, number] = [1, 10]
/** True expected demand at a price, for an average week: decreasing and convex. */
export const demandTruth = (price: number) => 12 - 4 * Math.log(price)
export const PRICE_GRID = Array.from(
  { length: 61 },
  (_, i) => PRICE_RANGE[0] + ((PRICE_RANGE[1] - PRICE_RANGE[0]) * i) / 60,
)

/** Training rows whose individual curves are returned. */
export const ICE_ROWS = 12

export type MonotoneInput = { n: number; noise: number; rounds: number; depth: number; rate: number; seed: number }

export type MonotoneResult = {
  price: number[]
  demand: number[]
  /** Partial dependence on price of the free and the constrained model, on PRICE_GRID. */
  pdFree: number[]
  pdConstrained: number[]
  /** Individual conditional expectation curves of the first ICE_ROWS training rows, per model, on PRICE_GRID. */
  ice: number[][][]
  /** The largest rise of any row's predicted demand between neighbouring grid prices (0 for a monotone model). */
  worstRise: number[]
  /** Test mean squared error of the free and the constrained model. */
  testMse: number[]
  /** Neighbouring grid prices between which the free model's partial dependence rises. */
  rises: number
}

/**
 * Weekly demand at a price p (uniform on [1, 10]) and a promotion indicator s: 12 − 4 log p + 2 s plus Gaussian noise.
 * Demand is non-increasing in price for every promotion state.
 */
export function demandRows(n: number, noise: number, seed: number, part: number): { x: number[][]; y: number[] } {
  const g = new Generator(keyFromPath(seed, part))
  const p = Array.from(toFlat(g.uniform([n], PRICE_RANGE[0], PRICE_RANGE[1])))
  const s = Array.from(toFlat(g.uniform([n], 0, 1)), (u) => (u < 0.3 ? 1 : 0))
  const e = Array.from(toFlat(g.normal([n], 0, noise)))
  return { x: p.map((v, i) => [v, s[i]]), y: p.map((v, i) => demandTruth(v) + 2 * s[i] - 2 * 0.3 + e[i]) }
}

/** A free and a price-constrained boosted model fitted to the same demand data, with their partial dependence on price. */
export function monotoneStudy(input: MonotoneInput): MonotoneResult {
  const { n, noise, rounds, depth, rate, seed } = input
  const train = demandRows(n, noise, seed, 1)
  const test = demandRows(2000, noise, seed, 2)
  const options = { rounds, depth, rate, minLeaf: 3 }
  const fitted = (
    [
      [0, 0],
      [-1, 0],
    ] as Monotone[][]
  ).map((c) => monotoneBoosting(train.x, train.y, c, options))
  const pd = fitted.map((f) => partialDependence(f, train.x, [0], { values: [PRICE_GRID] }))
  const worstRise = pd.map((r) =>
    Math.max(0, ...r.individual[0].flatMap((curve) => curve.slice(1).map((v, g) => v - curve[g]))),
  )
  const testMse = fitted.map((f) => {
    const p = toFlat(f.predict(test.x))
    return test.y.reduce((a, y, i) => a + (p[i] - y) ** 2, 0) / test.y.length
  })
  const pdFree = [...pd[0].average[0]]
  return {
    price: train.x.map((r) => r[0]),
    demand: train.y,
    pdFree,
    pdConstrained: [...pd[1].average[0]],
    ice: pd.map((r) => r.individual[0].slice(0, ICE_ROWS).map((c) => [...c])),
    worstRise,
    testMse,
    rises: pdFree.slice(1).filter((v, g) => v > pdFree[g] + 1e-9).length,
  }
}
