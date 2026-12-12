/**
 * Figure code for the nearest-neighbour notes, composed from omai-engine calls: two-moons and noisy-sine data from
 * omai-engine/datasets, k-nearest-neighbour classifiers and regressors from omai-engine/learn (uniform or
 * inverse-distance weights, any metric of omai-engine/distances), Wilson editing from omai-engine/learn/preprocessing,
 * Hart's condensing from omai-engine/learn/preprocessing, and the query logs of omai-engine's k-d and ball trees.
 */
import { generate } from 'omai-engine/data'
import { gaussianClasses, moons, sineCurve } from 'omai-engine/datasets'
import type { DistanceName } from 'omai-engine/distances'
import { pairwiseDistances } from 'omai-engine/distances'
import { kNeighboursClassifier, kNeighboursRegressor, neighbourIndex, type NeighbourWeighting } from 'omai-engine/learn'
import { editedNearestNeighbours, hartCondensing, type HartStep, standardScaler } from 'omai-engine/learn/preprocessing'
import { ballTree, kdTree } from 'omai-engine/numerics/spatial'
import { Generator, keyFromPath } from 'omai-engine/random'
import { tensor, toArray, toFlat } from 'omai-engine/tensor'

export type Vec2 = [number, number]

/** Labelled rows as plain arrays. */
export interface Labelled {
  readonly x: number[][]
  readonly y: number[]
}

/** Two moons from omai-engine/datasets as plain arrays; `part` separates training and test draws of one seed. */
export function moonsData(n: number, noise: number, seed: number, part: number): Labelled {
  const d = generate(moons, { knobs: { n, noise, spacing: 'random' }, key: keyFromPath(0, seed, part) }).data
  return { x: toArray(d.x) as number[][], y: Array.from(toFlat(d.y)) }
}

/** A regular grid over a box: its axes and its points row by row (y outer, x inner). */
export function grid2(xRange: Vec2, yRange: Vec2, nx: number, ny: number) {
  const gx = Array.from({ length: nx }, (_, i) => xRange[0] + ((xRange[1] - xRange[0]) * i) / (nx - 1))
  const gy = Array.from({ length: ny }, (_, j) => yRange[0] + ((yRange[1] - yRange[0]) * j) / (ny - 1))
  const pts = gy.flatMap((y) => gx.map((x): number[] => [x, y]))
  return { gx, gy, pts }
}

// ---------------------------------------------------------------- k-nearest neighbours: scale, metric, weights

/** What the classifier sees: the plotted coordinates with x₂ multiplied by `scale`, optionally standardised. */
export interface ScalingOptions {
  readonly k: number
  readonly weights: NeighbourWeighting
  readonly metric: DistanceName
  /** The factor x₂ is multiplied by before distances are taken (its unit). */
  readonly scale: number
  readonly standardise: boolean
}

/**
 * A k-nearest-neighbour classifier (omai-engine `kNeighboursClassifier`) trained on features whose second column is
 * measured in a unit `scale` times smaller, with or without standardisation (`standardScaler`) first. Returns the
 * class-1 probability on the grid (rows bottom-up; empty for an empty grid) and the test accuracy.
 */
export function scaledKnn(
  train: Labelled,
  test: Labelled,
  gridPts: number[][],
  ny: number,
  nx: number,
  o: ScalingOptions,
) {
  const unit = (rows: number[][]) => rows.map((r) => [r[0], r[1] * o.scale])
  const xs = unit(train.x)
  const scaler = o.standardise ? standardScaler().fit({ x: xs }) : undefined
  const view = (rows: number[][]) => (scaler ? (toArray(scaler.transform(unit(rows))) as number[][]) : unit(rows))
  const model = kNeighboursClassifier({
    nNeighbors: o.k,
    weights: o.weights,
    metric: o.metric,
    algorithm: 'brute',
  }).fit({
    x: view(train.x),
    y: train.y,
  })
  const proba = gridPts.length > 0 ? (toArray(model.predictProba(view(gridPts))) as number[][]) : []
  const p1 = Array.from({ length: ny }, (_, r) => Array.from({ length: nx }, (_, c) => proba[r * nx + c][1]))
  const predicted = toFlat(model.predict(view(test.x)))
  const accuracy = test.y.reduce((a, yi, i) => a + (predicted[i] === yi ? 1 : 0), 0) / test.y.length
  return { p1, accuracy }
}

// ---------------------------------------------------------------- nearest-neighbour regression

/** Noisy sine data from omai-engine/datasets with its true regression function on a plotting grid. */
export function sineData(n: number, noise: number, seed: number, nTest: number, plotX: number[]) {
  const draw = (m: number, part: number) =>
    generate(sineCurve, { knobs: { n: m, noise }, key: keyFromPath(0, seed, part) })
  const train = draw(n, 0)
  const test = draw(nTest, 1)
  const truthFn = train.truth.regressionFunction
  const truth = truthFn ? Array.from(toFlat(truthFn(tensor(plotX.map((v) => [v]))))) : plotX.map(() => 0)
  return {
    x: Array.from(toFlat(train.data.x)),
    y: Array.from(toFlat(train.data.y)),
    testX: Array.from(toFlat(test.data.x)),
    testY: Array.from(toFlat(test.data.y)),
    truth,
    bayes: noise * noise,
  }
}

/** The k-nearest-neighbour regressor (omai-engine `kNeighboursRegressor`) on 1-D inputs: its predictions at `at`. */
export function knnRegress(x: number[], y: number[], k: number, weights: NeighbourWeighting, at: number[]): number[] {
  const model = kNeighboursRegressor({ nNeighbors: k, weights, algorithm: 'brute' }).fit({ x: x.map((v) => [v]), y })
  return Array.from(toFlat(model.predict(at.map((v) => [v]))))
}

/** Mean squared error of the k-NN regressor on held-out points, for k = 1 … kMax. */
export function regressionErrorByK(
  d: { x: number[]; y: number[]; testX: number[]; testY: number[] },
  kMax: number,
  weights: NeighbourWeighting,
) {
  const ks = Array.from({ length: kMax }, (_, i) => i + 1)
  const test = ks.map((k) => {
    const p = knnRegress(d.x, d.y, k, weights, d.testX)
    return p.reduce((a, v, i) => a + (v - d.testY[i]) ** 2, 0) / p.length
  })
  return { ks, test }
}

/** The indices of the k training inputs nearest a 1-D query (omai-engine `neighbourIndex`). */
export function neighboursOf(x: number[], q: number, k: number): number[] {
  return [...neighbourIndex(x.map((v) => [v])).nearest([[q]], k)[0].indices]
}

// ---------------------------------------------------------------- condensing and editing

/**
 * The walk of Hart's condensed nearest neighbour (1968) through the rows in `order` (omai-engine `hartCondensing`,
 * one neighbour): the store starts with the first row, a row the 1-nearest-neighbour rule on the store misclassifies
 * joins it, and passes repeat until one adds nothing (or `maxPasses` are done). The engine also records a step each
 * time a later pass passes over a stored row; the walk drops those, so each step examines a row outside the store.
 */
export function hartWalk(
  data: Labelled,
  order: readonly number[],
  maxPasses = 20,
): { store: number[]; steps: HartStep[] } {
  const run = hartCondensing(data, { order, maxPasses })
  const stored = new Set<number>()
  const steps = run.steps.filter((s) => {
    if (stored.has(s.row)) return false
    if (s.added) stored.add(s.row)
    return true
  })
  return { store: run.store, steps }
}

/** A seeded order of the rows (omai-engine `Generator.permutation`). */
export function rowOrder(n: number, seed: number): number[] {
  return Array.from(toFlat(new Generator(keyFromPath(0, seed, 7)).permutation(n)))
}

/** Wilson editing (omai-engine `editedNearestNeighbours`): the rows whose k neighbours mostly share their class. */
export function wilsonEdit(data: Labelled, k: number): number[] {
  const r = editedNearestNeighbours({ nNeighbors: k, kindSel: 'mode', samplingStrategy: 'all' }).fitResample({
    x: data.x,
    y: data.y,
  })
  return Array.from(r.indices).sort((a, b) => a - b)
}

/** The 1-nearest-neighbour labels of `queries` given stored rows (omai-engine `neighbourIndex`). */
export function oneNnLabels(data: Labelled, rows: readonly number[], queries: number[][]): number[] {
  const index = neighbourIndex(rows.map((i) => data.x[i]))
  return index.nearest(queries, 1).map((h) => data.y[rows[h.indices[0]]])
}

// ---------------------------------------------------------------- the choice of distance

/** Two Gaussian classes sharing a correlated covariance (omai-engine `gaussianClasses`). */
export function correlatedClasses(n: number, seed: number): Labelled {
  const g = gaussianClasses(keyFromPath(0, seed, 3), {
    means: [
      [-0.9, -0.9],
      [0.9, 0.9],
    ],
    covariances: [
      [1.6, 1.2],
      [1.2, 1.6],
    ],
    n,
  })
  return { x: toArray(g.data.x) as number[][], y: Array.from(toFlat(g.data.y)) }
}

/**
 * Distances from a query to every grid point and to every data point under a named distance of omai-engine/distances
 * (`pairwiseDistances`); Mahalanobis takes the covariance of the data. Returns the field (rows bottom-up), the k
 * nearest data points and the k-th distance, whose level set is the ball holding them.
 */
export function metricField(
  data: number[][],
  q: Vec2,
  metric: DistanceName,
  k: number,
  gridPts: number[][],
  nx: number,
) {
  const options = metric === 'mahalanobis' ? { covariance: sampleCovariance(data) } : {}
  const toData = Array.from(toFlat(pairwiseDistances([q], data, metric, options)))
  const toGrid = gridPts.length > 0 ? Array.from(toFlat(pairwiseDistances(gridPts, [q], metric, options))) : []
  const order = toData.map((d, i) => [d, i] as const).sort((a, b) => a[0] - b[0] || a[1] - b[1])
  const nearest = order.slice(0, k).map(([, i]) => i)
  const radius = order[Math.min(k, order.length) - 1][0]
  const field = Array.from({ length: toGrid.length / nx }, (_, r) => toGrid.slice(r * nx, (r + 1) * nx))
  return { field, nearest, radius }
}

/** The sample covariance of 2-D rows (for the Mahalanobis distance's matrix). */
function sampleCovariance(rows: number[][]): number[][] {
  const n = rows.length
  const m = [0, 1].map((j) => rows.reduce((a, r) => a + r[j], 0) / n)
  const c = (i: number, j: number) => rows.reduce((a, r) => a + (r[i] - m[i]) * (r[j] - m[j]), 0) / (n - 1)
  return [
    [c(0, 0), c(0, 1)],
    [c(1, 0), c(1, 1)],
  ]
}

// ---------------------------------------------------------------- the cost of exact search

/** Input of {@link searchCost}. */
export interface SearchCostInput {
  readonly n: number
  readonly k: number
  readonly dims: readonly number[]
  readonly queries: number
  /** `cube`: uniform in [0, 1]^d; `plane`: uniform on a random 2-D plane through the cube, plus tiny noise. */
  readonly data: 'cube' | 'plane'
  readonly seed: number
}

/** Mean fraction of the n stored points whose distance an exact tree query computes, per dimension. */
export interface SearchCostResult {
  readonly dims: number[]
  readonly kd: number[]
  readonly ball: number[]
}

/**
 * The work of exact k-nearest-neighbour queries in omai-engine's k-d tree and ball tree (`kdTree`, `ballTree` with
 * query logs), as the fraction of stored points whose distance is computed, against the dimension. A brute-force scan
 * computes all of them (fraction 1).
 */
export function searchCost(input: SearchCostInput, progress: (fraction: number) => void = () => {}): SearchCostResult {
  const kd: number[] = []
  const ball: number[] = []
  input.dims.forEach((d, di) => {
    const g = new Generator(keyFromPath(0, input.seed, d))
    const draw = (m: number): number[][] => {
      if (input.data === 'cube') return toArray(g.uniform([m, d])) as number[][]
      const basis = toArray(g.normal([2, d])) as number[][]
      const t = toArray(g.uniform([m, 2])) as number[][]
      const noise = toArray(g.normal([m, d])) as number[][]
      return t.map((tt, i) =>
        Array.from({ length: d }, (_, j) => tt[0] * basis[0][j] + tt[1] * basis[1][j] + 1e-3 * noise[i][j]),
      )
    }
    const all = draw(input.n + input.queries)
    const data = all.slice(0, input.n)
    const queries = all.slice(input.n)
    const work = (tree: ReturnType<typeof kdTree>) => {
      const logs = tree.query(queries, input.k, { log: true }).logs ?? []
      return logs.reduce((a, l) => a + l.distanceEvaluations, 0) / (logs.length * input.n)
    }
    kd.push(work(kdTree(data, { leafSize: 10 })))
    ball.push(work(ballTree(data, { leafSize: 10 })))
    progress((di + 1) / input.dims.length)
  })
  return { dims: [...input.dims], kd, ball }
}
