/**
 * The data, model and counterfactual searches of the counterfactual-explanations figures, composed from omai-engine.
 *
 * - `feasibilityTask` stands in for a missing engine dataset (OMAI_ENGINE_GAPS.md DS-10, aifn-methods'
 *   `feasibilityTask`): two class blobs joined by a corridor of data along a lower arc, with an empty middle.
 * - `trainClassifier` trains the MLP of the figure with nn `fit` (minibatch Adam, weight decay on the weights).
 * - `wachterPath` and `diceSet` run omai's `wachterAlgorithm` and `diverseCounterfactualsAlgorithm` step by step,
 *   each iterate projected onto the actionability constraints by `projectActions`: the engine algorithms take immutable
 *   features only, not monotone ones (gap LT-7).
 * - `faceGraph` and `faceSearch` stand in for the FACE graph and search the engine lacks (gap LT-7): omai's
 *   `faceCounterfactual` builds only a k-NN graph weighted by length over density and filters by a density quantile;
 *   here the graph is an ε-graph with KDE weights, a k-NN graph or a plain ε-graph, with -log of the relative density
 *   as the cost, edges filtered by `actionViolations`, and Dijkstra from omai's `dijkstra`.
 * - `growingSpheresRecord` runs omai's `growingSpheresAlgorithm` step by step and records each ball and shell, the last
 *   shell's samples and the model evaluations (gap LT-7 asks for them from the engine).
 */
import { xy } from 'omai-engine/data'
import {
  type ActionConstraints,
  actionViolations,
  diverseCounterfactualsAlgorithm,
  growingSpheresAlgorithm,
  projectActions,
  wachterAlgorithm,
} from 'omai-engine/explain'
import { dijkstra, digraph } from 'omai-engine/graph'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { fit, mlp, Tanh } from 'omai-engine/nn'
import { cdist } from 'omai-engine/numerics/geometry'
import { lgamma } from 'omai-engine/numerics/special'
import { adam } from 'omai-engine/optim'
import { type Key, normal, split, uniform } from 'omai-engine/random'
import type { GaussianKde } from 'omai-engine/stats'
import {
  add,
  fromStorage,
  mul,
  sigmoid,
  square,
  sum,
  type Tensor,
  toFlat,
  treePaths,
  type Value,
} from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/**
 * n points in two dimensions: a class-0 blob at (-1.6, 0.6) (35%), a class-1 blob at (1.6, 0.9) (25%) and a corridor
 * (40%) along the lower arc (-1.6 cos πt, 0.6 - 2 sin πt), t ~ U(0, 1), labelled 1 where the jittered x₁ > 0. The jitter
 * is Gaussian, of standard deviation `noise` on the corridor and 0.3 on the blobs; each row picks its part with one
 * uniform draw. The space between the blobs near (0, 0.7) is empty, so the shortest move across the boundary from a
 * class-0 point lands where there are no data.
 *
 * @param key The key the rows are drawn from.
 * @param n The number of points.
 * @param noise The jitter's standard deviation on the corridor (default 0.15).
 * @returns The points `x` (n × 2, row-major) and the labels `y` (0 or 1).
 */
export function feasibilityTask(key: Key, n: number, noise = 0.15): { x: Float64Array; y: number[] } {
  const [partKey, jitterKey, arcKey] = split(key, 3)
  const u = toFlat(uniform(partKey, [n]))
  const e = toFlat(normal(jitterKey, [n, 2]))
  const t = toFlat(uniform(arcKey, [n]))
  const x = new Float64Array(2 * n)
  const y = new Array<number>(n)
  for (let i = 0; i < n; i++) {
    const [e1, e2, ui] = [e[2 * i] ?? 0, e[2 * i + 1] ?? 0, u[i] ?? 0]
    if (ui < 0.35) {
      x[2 * i] = -1.6 + 0.3 * e1
      x[2 * i + 1] = 0.6 + 0.3 * e2
      y[i] = 0
    } else if (ui < 0.6) {
      x[2 * i] = 1.6 + 0.3 * e1
      x[2 * i + 1] = 0.9 + 0.3 * e2
      y[i] = 1
    } else {
      const ti = t[i] ?? 0
      x[2 * i] = -1.6 * Math.cos(Math.PI * ti) + noise * e1
      x[2 * i + 1] = 0.6 - 2 * Math.sin(Math.PI * ti) + noise * e2
      y[i] = x[2 * i] > 0 ? 1 : 0
    }
  }
  return { x, y }
}

/** A trained binary classifier: its logit as a differentiable function of rows, and its logits at many rows. */
export interface Classifier {
  /** The logit of class 1 at rows `[m, 2]`, as `[m, 1]`, differentiable. */
  logit: (rows: Value) => Value
  /** The logits of class 1 at rows given as flat (x₁, x₂) pairs. */
  logits: (points: Float64Array) => Float64Array
}

/**
 * An MLP with two hidden tanh layers of `width` units, trained by Adam (step 0.02) on minibatches of 64 for `steps`
 * updates, on the binary cross-entropy of its logit plus (l2 / 2) times the sum of squared weights (biases free).
 *
 * @param x The points, n × 2 row-major.
 * @param y The labels.
 * @param options The hidden width, the number of updates, the weight decay and the seed of the weights and batches.
 * @returns The classifier.
 */
export function trainClassifier(
  x: Float64Array,
  y: readonly number[],
  options: { width: number; steps: number; l2?: number; key: Key },
): Classifier {
  const [initKey, batchKey] = split(options.key, 2)
  const net = mlp([2, options.width, options.width, 1], { activation: () => new Tanh(), key: initKey })
  const rows = Array.from({ length: y.length }, (_, i) => [x[2 * i] ?? 0, x[2 * i + 1] ?? 0])
  const l2 = options.l2 ?? 1e-3
  const { params } = fit(
    net,
    xy(
      rows,
      y.map((v) => [v]),
    ),
    {
      loss: (p, t) => binaryCrossEntropyWithLogits(p, t),
      phases: [{ optimizer: adam({ learningRate: 0.02 }), steps: options.steps }],
      batchSize: 64,
      key: batchKey,
      penalty: (p) => {
        let total: Value = fromStorage(Float64Array.of(0), [], 'float64')
        for (const [path, w] of Object.entries(treePaths(p)))
          if (path.endsWith('weight')) total = add(total, sum(square(w)))
        return mul(l2 / 2, total)
      },
    },
  )
  const logit = (v: Value) => net.apply(params, v)
  return {
    logit,
    logits: (points) => Float64Array.from(toFlat(logit(fromStorage(points, [points.length / 2, 2], 'float64')))),
  }
}

const rowTensor = (p: readonly number[]) => fromStorage(Float64Array.from(p), [1, p.length], 'float64')

/** Options of `wachterPath`. */
export interface WachterPathOptions {
  /** The logit to reach, and how close counts (in logits). */
  target: number
  tolerance: number
  /** Feature scales of the L1 distance (the median absolute deviations). */
  scales: readonly number[]
  constraints: ActionConstraints
  /** Proximal-gradient iterations per value of the loss weight λ, and values of λ (doubled each round). */
  maxIterations: number
  maxRounds: number
}

/**
 * Wachter et al.'s counterfactual by omai's `wachterAlgorithm` (λ (f(x') - target)² plus the MAD-weighted L1 distance,
 * minimised by proximal gradient with λ doubled each round), each iterate projected onto the constraints.
 *
 * @param logit The model: rows to logits.
 * @param query The point x.
 * @param options The target logit, tolerance, scales, constraints and budgets.
 * @returns Every iterate from x on, and the last one.
 */
export function wachterPath(
  logit: (rows: Value) => Value,
  query: readonly number[],
  options: WachterPathOptions,
): { path: number[][]; counterfactual: number[] } {
  const base = wachterAlgorithm(logit, query, {
    target: options.target,
    tolerance: options.tolerance,
    scales: options.scales,
    immutable: options.constraints.immutable ?? [],
    maxIterations: options.maxIterations,
    maxRounds: options.maxRounds,
  })
  const algorithm: typeof base = {
    ...base,
    step: (s, ctx) => {
      const next = base.step(s, ctx)
      const point = Float64Array.from(projectActions(query, next.point, options.constraints))
      if (point.every((v, j) => v === next.point[j])) return next
      return { ...next, point, value: toFlat(logit(rowTensor(Array.from(point))))[0] ?? 0 }
    },
  }
  const path = Array.from(iterate(algorithm, { maxSteps: options.maxIterations * options.maxRounds }), ({ state }) =>
    Array.from(state.point),
  )
  return { path, counterfactual: path[path.length - 1] ?? [...query] }
}

/**
 * DiCE counterfactuals by omai's `diverseCounterfactualsAlgorithm` (k points moved by Adam on a hinge loss towards
 * class 1, their scaled-L1 proximity to x and the log-determinant of their diversity kernel), the start and every
 * iterate projected onto the constraints.
 *
 * @param logit The model: rows to logits.
 * @param query The point x.
 * @param options The number of points, Adam steps, feature scales, constraints and the key of the random start.
 * @returns The k counterfactuals.
 */
export function diceSet(
  logit: (rows: Value) => Value,
  query: readonly number[],
  options: { count: number; steps: number; scales: readonly number[]; constraints: ActionConstraints; key: Key },
): number[][] {
  const d = query.length
  const k = options.count
  const base = diverseCounterfactualsAlgorithm((rows) => sigmoid(logit(rows)), query, {
    count: k,
    scales: options.scales,
    // aifn's start: x plus a standard normal draw in units of each feature's scale; omai's spread is one number.
    spread: options.scales.reduce((a, v) => a + v, 0) / d,
    key: options.key,
  })
  const project = (c: Float64Array) =>
    Float64Array.from({ length: k * d }, (_, i) => {
      const r = Math.floor(i / d)
      return projectActions(query, Array.from(c.subarray(r * d, (r + 1) * d)), options.constraints)[i % d] ?? 0
    })
  const algorithm: typeof base = {
    ...base,
    init: (key) => {
      const s = base.init(key)
      return { ...s, c: project(s.c) }
    },
    step: (s, ctx) => {
      const next = base.step(s, ctx)
      return { ...next, c: project(next.c) }
    },
  }
  let last = algorithm.init(options.key)
  for (const { state } of iterate(algorithm, { maxSteps: options.steps })) last = state
  return Array.from({ length: k }, (_, r) => Array.from(last.c.subarray(r * d, (r + 1) * d)))
}

/** The kinds of FACE graph: an ε-graph weighted by KDE density, a k-NN graph, or an ε-graph weighted by length. */
export type FaceGraphKind = 'kde' | 'knn' | 'epsilon'

/** How a FACE graph is built and which moves it allows. */
export interface FaceGraphOptions {
  graph: FaceGraphKind
  /** The longest edge of the ε-graphs. */
  epsilon: number
  /** Neighbours per point of the k-NN graph. */
  k: number
  constraints: ActionConstraints
  /** The Gaussian KDE of the data (for `kde`). */
  kde: GaussianKde
}

/** The part of a FACE graph among the data points (nodes 0 … n - 1), which does not depend on the query. */
export interface FaceDataGraph {
  points: Float64Array
  options: FaceGraphOptions
  /** Directed edges `[from, to]` and their weights. */
  edges: [number, number][]
  weights: number[]
  /** The distance from each point to its k-th nearest other point (5-th for the ε-graphs). */
  kth: Float64Array
  /** The log density at each point, and its largest value. */
  logDensity: number[]
  top: number
}

/** A FACE graph over the data (nodes 0 … n - 1) and the query (node n). */
export interface FaceGraph {
  /** The data, n × 2 row-major, and the query. */
  points: Float64Array
  query: readonly number[]
  edges: [number, number][]
  weights: number[]
  /** Relative density in (0, 1] at each data point and at the query (index n). */
  density: Float64Array
}

const D2 = 2
const logUnitBall = (D2 / 2) * Math.log(Math.PI) - (toFlat(lgamma(D2 / 2 + 1))[0] ?? 0)
/** The k-NN density estimate (k/n)/(V_d r^d) at distance r to the k-th neighbour, as a log. */
const knnLogDensity = (k: number, n: number, r: number) =>
  Math.log(k / n) - logUnitBall - D2 * Math.log(Math.max(r, 1e-300))
/** The FACE cost of a relative density p̃: -log p̃, at least 0. */
const faceCost = (relative: number) => Math.max(0, -Math.log(Math.max(Math.min(1, relative), 1e-300)))
const kdeLog = (kde: GaussianKde, at: Float64Array) =>
  at.length === 0 ? [] : toFlat(kde.logpdf(fromStorage(at, [at.length / D2, D2], 'float64')))

/** The weight of an edge of the given length whose midpoint has the given log density (for `kde`). */
function edgeWeight(base: { options: FaceGraphOptions; top: number }, n: number, length: number, midLog: number) {
  const { graph, k } = base.options
  if (graph === 'kde') return faceCost(Math.exp(midLog - base.top)) * length
  if (graph === 'knn') return faceCost(Math.exp(knnLogDensity(k, n, length) - base.top)) * length
  return length
}

/**
 * The FACE graph of Poyiadzi et al. (2020) among the data points, standing in for the engine's (gap LT-7); `faceGraph`
 * adds the query to it. Each edge weighs f(p̃)·‖xᵢ - xⱼ‖ with f(p̃) = -log p̃ and p̃ the density relative to its
 * largest value at a data point: `kde`, an ε-graph with p̃ from the Gaussian KDE at the edge's midpoint; `knn`, each
 * point joined to its k nearest (and they to it), p̃ from the k-NN estimate (k/n)/(V_d ‖xᵢ - xⱼ‖^d); `epsilon`, an
 * ε-graph weighted by length alone. Edges whose move breaks the actionability constraints are left out.
 *
 * @param points The data, n × 2 row-major.
 * @param options The kind of graph, ε, k, the constraints and the fitted KDE of the data.
 * @returns The graph among the data.
 */
export function faceDataGraph(points: Float64Array, options: FaceGraphOptions): FaceDataGraph {
  const n = points.length / D2
  const rows = fromStorage(points, [n, D2], 'float64')
  const D = toFlat(cdist(rows, rows))
  const kk = options.graph === 'knn' ? options.k : 5
  const kth = Float64Array.from({ length: n }, (_, i) => {
    const row = Array.from({ length: n }, (_, j) => (j === i ? Infinity : (D[i * n + j] ?? Infinity)))
    return row.sort((a, b) => a - b)[Math.min(kk, n - 1) - 1] ?? Infinity
  })
  const logDensity =
    options.graph === 'kde' ? kdeLog(options.kde, points) : Array.from(kth, (r) => knnLogDensity(kk, n, r))
  const top = Math.max(...logDensity)
  const rowOf = (i: number) => [points[D2 * i] ?? 0, points[D2 * i + 1] ?? 0]
  const edges: [number, number][] = []
  const lengths: number[] = []
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      if (i === j) continue
      const dij = D[i * n + j] ?? Infinity
      const linked = options.graph === 'knn' ? dij <= (kth[i] ?? 0) || dij <= (kth[j] ?? 0) : dij <= options.epsilon
      if (!linked || actionViolations(rowOf(i), rowOf(j), options.constraints).length > 0) continue
      edges.push([i, j])
      lengths.push(dij)
    }
  const mid = new Float64Array(options.graph === 'kde' ? edges.length * D2 : 0)
  if (options.graph === 'kde')
    edges.forEach(([i, j], e) => {
      for (let c = 0; c < D2; c++) mid[e * D2 + c] = ((points[i * D2 + c] ?? 0) + (points[j * D2 + c] ?? 0)) / 2
    })
  const midLog = kdeLog(options.kde, mid)
  const base = { options, top }
  const weights = lengths.map((len, e) => edgeWeight(base, n, len, midLog[e] ?? -Infinity))
  return { points, options, edges, weights, kth, logDensity, top }
}

/**
 * The FACE graph with the query as node n: the data graph plus the query's edges, built by the same rules (an ε-ball
 * around the query, or its k nearest data points and the points it is among the k nearest of).
 *
 * @param base The graph among the data.
 * @param query The query point.
 * @returns The whole graph and the relative densities.
 */
export function faceGraph(base: FaceDataGraph, query: readonly number[]): FaceGraph {
  const { points, options } = base
  const n = points.length / D2
  const q = fromStorage(Float64Array.from(query), [1, D2], 'float64')
  const Dq = toFlat(cdist(q, fromStorage(points, [n, D2], 'float64')))
  const kk = options.graph === 'knn' ? options.k : 5
  const kthQ = [...Dq].sort((a, b) => a - b)[Math.min(kk, n) - 1] ?? Infinity
  const queryLog =
    options.graph === 'kde'
      ? (kdeLog(options.kde, Float64Array.from(query))[0] ?? -Infinity)
      : knnLogDensity(kk, n, kthQ)
  const density = Float64Array.from([...base.logDensity, queryLog], (l) => Math.min(1, Math.exp(l - base.top)))
  const rowOf = (i: number) => (i === n ? [...query] : [points[D2 * i] ?? 0, points[D2 * i + 1] ?? 0])
  const edges: [number, number][] = []
  const lengths: number[] = []
  for (let j = 0; j < n; j++) {
    const dj = Dq[j] ?? Infinity
    const linked = options.graph === 'knn' ? dj <= kthQ || dj <= (base.kth[j] ?? 0) : dj <= options.epsilon
    if (!linked) continue
    for (const [a, b] of [
      [n, j],
      [j, n],
    ] as const) {
      if (actionViolations(rowOf(a), rowOf(b), options.constraints).length > 0) continue
      edges.push([a, b])
      lengths.push(dj)
    }
  }
  const mid = new Float64Array(options.graph === 'kde' ? edges.length * D2 : 0)
  if (options.graph === 'kde')
    edges.forEach(([a, b], e) => {
      const [pa, pb] = [rowOf(a), rowOf(b)]
      for (let c = 0; c < D2; c++) mid[e * D2 + c] = ((pa[c] ?? 0) + (pb[c] ?? 0)) / 2
    })
  const midLog = kdeLog(options.kde, mid)
  const weights = lengths.map((len, e) => edgeWeight(base, n, len, midLog[e] ?? -Infinity))
  return {
    points,
    query,
    edges: [...base.edges, ...edges],
    weights: [...base.weights, ...weights],
    density,
  }
}

/** A FACE counterfactual: the data row reached, its path from the query, its cost and the candidates. */
export interface FaceResult {
  /** The row chosen, or -1 when no candidate is reachable. */
  index: number
  counterfactual: number[] | null
  /** Node path from the query (node n) to the counterfactual; empty when unreachable. */
  path: number[]
  cost: number
  /** Rows meeting both thresholds. */
  candidates: number[]
}

/**
 * The cheapest FACE candidate: Dijkstra from the query over the graph, then the reachable row with the smallest path
 * cost among those the classifier gives class 1 with probability at least t_p and whose relative density is at least
 * t_d.
 *
 * @param g The graph.
 * @param probability The classifier's probability of class 1 at each data row.
 * @param options The thresholds t_p and t_d.
 * @returns The counterfactual, its path and cost, and the candidates.
 */
export function faceSearch(
  g: FaceGraph,
  probability: ArrayLike<number>,
  options: { predictionThreshold: number; densityThreshold: number },
): FaceResult {
  const d = g.query.length
  const n = g.points.length / d
  const sp = dijkstra(
    digraph(
      g.edges.map(([i, j], e) => [i, j, g.weights[e] ?? 0]),
      { nodes: n + 1 },
    ),
    n,
  )
  const candidates: number[] = []
  for (let i = 0; i < n; i++)
    if ((probability[i] ?? 0) >= options.predictionThreshold && (g.density[i] ?? 0) >= options.densityThreshold)
      candidates.push(i)
  let index = -1
  let best = Infinity
  for (const i of candidates) {
    const cost = sp.distance[i] ?? Infinity
    if (cost < best) {
      best = cost
      index = i
    }
  }
  const path: number[] = []
  for (let v = index, guard = 0; v >= 0 && guard <= n + 1; v = sp.predecessor[v] ?? -1, guard++) {
    path.push(v)
    if (v === n) break
  }
  path.reverse()
  return {
    index,
    counterfactual: index >= 0 ? Array.from(g.points.subarray(index * d, (index + 1) * d)) : null,
    path: index >= 0 ? path : [],
    cost: best,
    candidates,
  }
}

/** One ball or shell a Growing Spheres search sampled: its radii and the enemies in it. */
export interface SphereLayer {
  inner: number
  outer: number
  enemies: number
}

/** A recorded Growing Spheres search. */
export interface GrowingSpheresRecord {
  layers: SphereLayer[]
  /** The last layer's samples, flat (x₁, x₂) pairs. */
  samples: Float64Array
  /** Rows the classifier was asked about, the query's own included. */
  evaluations: number
  /** The closest enemy found, and it with features moved back to x's while it stays an enemy; null without one. */
  enemy: number[] | null
  sparse: number[] | null
}

/**
 * Growing Spheres (Laugel et al. 2018) by omai's `growingSpheresAlgorithm`, stepped by `iterate`: balls of halving
 * radius while they hold an enemy, then shells of growing radius until one does, then sparsification. An enemy is a
 * sample the classifier puts in the other class from x.
 *
 * @param classify The classifier: rows `[m, d]` to a class per row `[m]`.
 * @param query The point x.
 * @param options The first radius, samples per layer, the constraints and the key.
 * @returns The layers, the last layer's samples, the evaluations, the enemy and its sparse form.
 */
export function growingSpheresRecord(
  classify: (rows: Tensor) => Tensor,
  query: readonly number[],
  options: { radius: number; samples: number; constraints: ActionConstraints; key: Key },
): GrowingSpheresRecord {
  let evaluations = 0
  let lastBatch: { rows: Float64Array; classes: number[] } = { rows: new Float64Array(0), classes: [] }
  let lastLayer: Float64Array = new Float64Array(0)
  const recording = (rows: Tensor): Tensor => {
    const out = classify(rows)
    const m = rows.shape[0] ?? 0
    evaluations += m
    lastBatch = { rows: Float64Array.from(toFlat(rows)), classes: toFlat(out) }
    if (m === options.samples) lastLayer = lastBatch.rows
    return out
  }
  const own = toFlat(recording(rowTensor(query)))[0]
  const algorithm = growingSpheresAlgorithm(recording, query, {
    accept: (c) => c !== own,
    radius: options.radius,
    nSamples: options.samples,
    maxLayers: 200,
    constraints: options.constraints,
    key: options.key,
  })
  const layers: SphereLayer[] = []
  let previous = algorithm.init(options.key)
  let last = previous
  for (const { t, state } of iterate(algorithm, { maxSteps: 30 + 200 + query.length + 2 })) {
    if (t > 0 && (previous.phase === 'shrink' || previous.phase === 'grow')) {
      const shrink = previous.phase === 'shrink'
      layers.push({
        inner: shrink ? 0 : previous.lo,
        outer: shrink ? previous.radius : previous.lo + previous.radius,
        enemies: lastBatch.classes.filter((c) => c !== own).length,
      })
    }
    previous = state
    last = state
  }
  return {
    layers,
    samples: lastLayer,
    evaluations,
    enemy: last.found ? [...last.found.p] : null,
    sparse: last.found ? [...last.point] : null,
  }
}
