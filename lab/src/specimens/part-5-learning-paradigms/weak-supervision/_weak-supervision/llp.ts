/**
 * The weak-supervision pages' compute, composed from omai-engine: the Gaussian XOR (omai's `xor` generator) and the
 * half-kernel (two nested noisy half-ellipses, from keyed uniform draws), bags with requested class proportions, LP-LLP
 * (label propagation for label proportions, Poyiadzi, Santos-Rodriguez and Twomey 2018) on omai's distances and linear
 * solve, its γ chosen by smoothness, active learning with an LLP-oracle (Poyiadzi, Santos-Rodriguez and Twomey 2019),
 * and the comparison against the proportion loss (omai's `labelProportionClassifier` on random Fourier features).
 */
import { generate } from 'omai-engine/data'
import { xor } from 'omai-engine/datasets'
import { randomFourierFeatures, rbfKernel } from 'omai-engine/kernels'
import { bagData, labelProportionClassifier } from 'omai-engine/learn'
import { cdist } from 'omai-engine/numerics/geometry'
import { solve } from 'omai-engine/numerics/linalg'
import { keyFromPath, permutation, uniform } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

export type Rows = number[][]
export type Dataset = 'xor' | 'half-kernel'
export type Points = { x: Rows; y: number[] }

const keyOf = (path: string, ...more: (string | number)[]) => keyFromPath(0, path, ...more)

/**
 * Two nested noisy half-ellipses (radii 20 and 35 around (−20, 0), the vertical axis squashed by 0.6, uniform noise of
 * width 4, everything scaled by 0.05), class 1 the inner arc: the first ⌈n/2⌉ rows, then the outer arc (class 0).
 */
export function halfKernel(path: string, n: number): Points {
  const phi = toFlat(uniform(keyOf(path, 'phi'), [n]))
  const u = toFlat(uniform(keyOf(path, 'noise'), [n, 2]))
  const ones = Math.ceil(n / 2)
  const x: Rows = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const c = i < ones ? 1 : 0
    const r = c === 1 ? 20 : 35
    const a = Math.PI * phi[i]
    x.push([
      0.05 * (-20 + r * Math.sin(a) + 4 * (u[2 * i] - 0.5)),
      0.05 * (0.6 * r * Math.cos(a) + 4 * (u[2 * i + 1] - 0.5)),
    ])
    y.push(c)
  }
  return { x, y }
}

/** The Gaussian XOR (four blobs of standard deviation `sd` at (±1, ±1); class 1 where the signs differ) or the half-kernel. */
export function makeData(kind: Dataset, n: number, sd: number, path: string): Points {
  if (kind === 'half-kernel') return halfKernel(path, n)
  const d = generate(xor, { knobs: { n, noise: sd, separation: 1 }, key: keyOf(path) }).data
  return { x: toArray(d.x) as Rows, y: Array.from(toFlat(d.y), Number) }
}

// ── Bags ──────────────────────────────────────────────────────────────────────────────────────────────────────────

/** Each bag's realised class proportions (B × C); an empty bag is uniform. */
export function bagProportionsOf(bags: ArrayLike<number>, labels: ArrayLike<number>, B: number, C = 2): Rows {
  const out = Array.from({ length: B }, () => new Array<number>(C).fill(0))
  const size = new Array<number>(B).fill(0)
  for (let i = 0; i < bags.length; i++) {
    if (bags[i] < 0) continue
    out[bags[i]][labels[i]]++
    size[bags[i]]++
  }
  return out.map((row, k) => row.map((v) => (size[k] > 0 ? v / size[k] : 1 / C)))
}

/**
 * Split labelled points into B bags of near-equal size with the requested class proportions (B × C), each bag taking
 * its share of every class by largest remainders, drawn from each class in a keyed random order; when a class runs
 * out the bag fills from the class with the most points left, so the realised proportions (returned) can differ.
 */
export function bagsByProportion(
  path: string,
  labels: ArrayLike<number>,
  wanted: Rows,
): { bags: Int32Array; proportions: Rows } {
  const B = wanted.length
  const C = wanted[0]?.length ?? 2
  const n = labels.length
  const sizes = Array.from({ length: B }, (_, k) => Math.floor(n / B) + (k < n % B ? 1 : 0))
  const pools = Array.from({ length: C }, (_, c) => {
    const members = Array.from({ length: n }, (_, i) => i).filter((i) => labels[i] === c)
    const order = toFlat(permutation(keyOf(path, 'class', c), members.length))
    return Array.from(order, (o) => members[o])
  })
  const bags = new Int32Array(n).fill(-1)
  for (let k = 0; k < B; k++) {
    const m = sizes[k]
    const total = wanted[k].reduce((a, v) => a + v, 0)
    const want = wanted[k].map((p) => (total > 0 ? (m * p) / total : m / C))
    const counts = want.map(Math.floor)
    const order = want.map((w, c) => [w - Math.floor(w), c]).sort((a, b) => b[0] - a[0] || a[1] - b[1])
    for (let r = 0; r < m - counts.reduce((a, v) => a + v, 0); r++) counts[order[r][1]]++
    for (let c = 0; c < C; c++)
      for (let r = 0; r < counts[c]; r++) {
        let from = c
        if (pools[from].length === 0) from = pools.reduce((best, p, j) => (p.length > pools[best].length ? j : best), 0)
        const i = pools[from].pop()
        if (i !== undefined) bags[i] = k
      }
  }
  return { bags, proportions: bagProportionsOf(bags, labels, B, C) }
}

// ── LP-LLP ────────────────────────────────────────────────────────────────────────────────────────────────────────

export type LpOptions = {
  /** γ of the similarity exp(−γ‖xᵢ − xⱼ‖²). */
  gamma: number
  /** Keep each point's k nearest neighbours (symmetrised); 0 keeps the full graph. */
  neighbours?: number
  /** α ∈ (0, 1), the weight of the neighbours (default 0.5). */
  alpha?: number
  /** Stop when a step moves F by less than this in the max norm (default 1e-4; 0 runs every step). */
  tolerance?: number
}

/** LP-LLP's graph: the random walk S = D⁻¹W and the propagation (1 − α)(I − αS)⁻¹, both n × n row-major. */
export function lpllpGraph(x: Rows, o: LpOptions): { n: number; walk: Float64Array; propagation: Float64Array } {
  const n = x.length
  const alpha = o.alpha ?? 0.5
  const D = toFlat(cdist(x, x, 'sqeuclidean'))
  const W = Float64Array.from(D, (d, k) => (Math.floor(k / n) === k % n ? 0 : Math.exp(-o.gamma * d)))
  const kNear = Math.min(o.neighbours ?? 0, n - 1)
  if (kNear > 0) {
    const keep = new Uint8Array(n * n)
    for (let i = 0; i < n; i++) {
      const order = Array.from({ length: n }, (_, j) => j)
        .filter((j) => j !== i)
        .sort((a, b) => D[i * n + a] - D[i * n + b] || a - b)
      for (let r = 0; r < kNear; r++) {
        keep[i * n + order[r]] = 1
        keep[order[r] * n + i] = 1
      }
    }
    for (let k = 0; k < W.length; k++) if (!keep[k]) W[k] = 0
  }
  const walk = new Float64Array(n * n)
  for (let i = 0; i < n; i++) {
    let d = 0
    for (let j = 0; j < n; j++) d += W[i * n + j]
    for (let j = 0; j < n; j++) walk[i * n + j] = d > 0 ? W[i * n + j] / d : 0
  }
  const A: Rows = []
  const I: Rows = []
  for (let i = 0; i < n; i++) {
    A.push(Array.from({ length: n }, (_, j) => (i === j ? 1 : 0) - alpha * walk[i * n + j]))
    I.push(Array.from({ length: n }, (_, j) => (i === j ? 1 - alpha : 0)))
  }
  return { n, walk, propagation: Float64Array.from(toFlat(solve(A, I))) }
}

/** One LP-LLP state: the scores after t propagate-and-project steps (two classes; F is n × 2 row-major). */
export type LpState = {
  t: number
  /** F after the projection (the bags' proportions at t = 0; ½ for a point in no bag). */
  scores: Float64Array
  /** F after this step's propagation, before the projection (equal to `scores` at t = 0). */
  propagated: Float64Array
  /** Argmax of each row of `scores` (class 0 on a tie). */
  labels: Int32Array
  /** The bags' class masses Σᵢ F_ic after the projection, B × 2 row-major. */
  mass: Float64Array
  /** The same before the projection. */
  propagatedMass: Float64Array
  /** max |mass − n_k π_kc| before the projection. */
  violation: number
  /** Alternating-projection cycles this step took. */
  projections: number
  /** max |F_t − F_{t−1}| (Infinity at t = 0). */
  change: number
}

function bagMass(F: Float64Array, bags: Int32Array, B: number): Float64Array {
  const mass = new Float64Array(2 * B)
  for (let i = 0; i < bags.length; i++)
    if (bags[i] >= 0) {
      mass[2 * bags[i]] += F[2 * i]
      mass[2 * bags[i] + 1] += F[2 * i + 1]
    }
  return mass
}

/**
 * The projection of LP-LLP: alternating projections between the bags' class masses (an affine set: each group of
 * entries (bag k, class c) shifted equally to sum to n_k π_kc; points in no bag are free) and each row on the
 * probability simplex, rows last, until a cycle moves F by less than 1e-9 (at most 2000 cycles).
 */
function projector(bags: Int32Array, targets: Float64Array) {
  const n = bags.length
  const groupSize = new Float64Array(targets.length)
  for (let i = 0; i < n; i++) if (bags[i] >= 0) groupSize[2 * bags[i]] = groupSize[2 * bags[i] + 1] += 1
  return (G: Float64Array) => {
    const F = Float64Array.from(G)
    let cycles = 0
    for (; cycles < 2000;) {
      cycles++
      const sum = new Float64Array(targets.length)
      for (let i = 0; i < n; i++)
        if (bags[i] >= 0) {
          sum[2 * bags[i]] += F[2 * i]
          sum[2 * bags[i] + 1] += F[2 * i + 1]
        }
      let change = 0
      for (let i = 0; i < n; i++) {
        let a = F[2 * i]
        let b = F[2 * i + 1]
        const k = bags[i]
        if (k >= 0) {
          a += (targets[2 * k] - sum[2 * k]) / groupSize[2 * k]
          b += (targets[2 * k + 1] - sum[2 * k + 1]) / groupSize[2 * k + 1]
        }
        // The two-entry simplex projection (omai's projectSimplex, row by row, costs ~12 µs a call: too slow here).
        const p = Math.min(1, Math.max(0, (a - b + 1) / 2))
        change = Math.max(change, Math.abs(p - F[2 * i]), Math.abs(1 - p - F[2 * i + 1]))
        F[2 * i] = p
        F[2 * i + 1] = 1 - p
      }
      if (change < 1e-9) break
    }
    return { F, cycles }
  }
}

/** LP-LLP: step 0 puts each point at its bag's proportions; each step propagates F ← PF, then projects. */
export function* lpllpSteps(x: Rows, bags: Int32Array, proportions: Rows, o: LpOptions, graph = lpllpGraph(x, o)) {
  const n = x.length
  const B = proportions.length
  const sizes = new Float64Array(B)
  for (const b of bags) if (b >= 0) sizes[b]++
  const targets = Float64Array.from({ length: 2 * B }, (_, k) => sizes[k >> 1] * proportions[k >> 1][k & 1])
  const project = projector(bags, targets)
  const P = graph.propagation
  const labelsOf = (F: Float64Array) => Int32Array.from({ length: n }, (_, i) => (F[2 * i + 1] > F[2 * i] ? 1 : 0))
  const state = (t: number, F: Float64Array, G: Float64Array, projections: number, change: number): LpState => {
    const before = bagMass(G, bags, B)
    let violation = 0
    for (let k = 0; k < before.length; k++) violation = Math.max(violation, Math.abs(before[k] - targets[k]))
    return {
      t,
      scores: F,
      propagated: G,
      labels: labelsOf(F),
      mass: bagMass(F, bags, B),
      propagatedMass: before,
      violation,
      projections,
      change,
    }
  }
  const F0 = Float64Array.from({ length: 2 * n }, (_, k) => {
    const b = bags[k >> 1]
    return b < 0 ? 0.5 : proportions[b][k & 1]
  })
  let s = state(0, F0, F0, 0, Infinity)
  yield s
  for (;;) {
    const F = s.scores
    const G = new Float64Array(2 * n)
    for (let i = 0; i < n; i++) {
      let a = 0
      let b = 0
      for (let j = 0; j < n; j++) {
        const p = P[i * n + j]
        a += p * F[2 * j]
        b += p * F[2 * j + 1]
      }
      G[2 * i] = a
      G[2 * i + 1] = b
    }
    const r = project(G)
    let change = 0
    for (let k = 0; k < F.length; k++) change = Math.max(change, Math.abs(r.F[k] - F[k]))
    s = state(s.t + 1, r.F, G, r.cycles, change)
    yield s
  }
}

/** Every LP-LLP state up to `steps`, or to convergence (a step moving F by less than `tolerance`, default 1e-4). */
export function lpllpRun(
  x: Rows,
  bags: Int32Array,
  proportions: Rows,
  o: LpOptions,
  steps: number,
  graph?: ReturnType<typeof lpllpGraph>,
): LpState[] {
  const tol = o.tolerance ?? 1e-4
  const out: LpState[] = []
  for (const s of lpllpSteps(x, bags, proportions, o, graph)) {
    out.push(s)
    if (s.t >= steps || s.change < tol) break
  }
  return out
}

/** LP-LLP's final state (at most `steps`, default 300). */
export function lpllp(
  x: Rows,
  bags: Int32Array,
  proportions: Rows,
  o: LpOptions,
  steps = 300,
  graph?: ReturnType<typeof lpllpGraph>,
): LpState {
  const run = lpllpRun(x, bags, proportions, o, steps, graph)
  return run[run.length - 1]
}

export const accuracy = (truth: ArrayLike<number>, labels: ArrayLike<number>) => {
  let hit = 0
  for (let i = 0; i < truth.length; i++) if (truth[i] === labels[i]) hit++
  return truth.length ? hit / truth.length : Number.NaN
}

/**
 * The paper's γ heuristic, using the bags only: for each γ run LP-LLP to convergence and score its smoothness on its
 * own graph, Σ_c f̄_cᵀ S f̄_c with f̄ = F − 1/C; the smoothest γ is chosen. The hidden-label accuracy at each γ is
 * returned too, for judging the choice. A generator: it yields the share of the grid done.
 */
export function* gammaSearch(
  x: Rows,
  truth: number[],
  bags: Int32Array,
  proportions: Rows,
  gammas: readonly number[],
  steps = 120,
): Generator<number, { gamma: number; scores: number[]; accuracies: number[] }> {
  const scores: number[] = []
  const accuracies: number[] = []
  let best = 0
  for (const [g, gamma] of gammas.entries()) {
    const graph = lpllpGraph(x, { gamma })
    const s = lpllp(x, bags, proportions, { gamma }, steps, graph)
    const n = x.length
    const F = Float64Array.from(s.scores, (v) => v - 0.5)
    let score = 0
    for (let i = 0; i < n; i++) {
      let a = 0
      let b = 0
      for (let j = 0; j < n; j++) {
        a += graph.walk[i * n + j] * F[2 * j]
        b += graph.walk[i * n + j] * F[2 * j + 1]
      }
      score += F[2 * i] * a + F[2 * i + 1] * b
    }
    scores.push(score)
    accuracies.push(accuracy(truth, s.labels))
    if (score > scores[best]) best = g
    yield (g + 1) / gammas.length
  }
  return { gamma: gammas[best], scores, accuracies }
}

// ── Active learning with label proportions ────────────────────────────────────────────────────────────────────────

export type ActiveStrategy = 'us-lp' | 'us-mass' | 'us-exact' | 'random'
export const ACTIVE_STRATEGIES: readonly ActiveStrategy[] = ['us-lp', 'us-mass', 'us-exact', 'random']

export type ActiveProblem = { x: Rows; labels: number[]; bags: Int32Array; proportions: Rows; test: number[] }

/**
 * The paper's start: 30% held out for testing, two bags of 16 drawn from the rest with class-1 shares 0.75 and 0.25
 * (each takes round(16 p) class-1 points and fills with class 0, in a keyed random order); every other point is in
 * the pool. The bags' proportions are their realised shares.
 */
export function activeProblem(path: string, data: Points): ActiveProblem {
  const y = data.y
  const n = y.length
  const order = Array.from(toFlat(permutation(keyOf(path, 'split'), n)))
  const test = order.slice(0, Math.round(0.3 * n))
  const rest = order.slice(test.length)
  const bags = new Int32Array(n).fill(-1)
  const ones = rest.filter((i) => y[i] === 1)
  const zeros = rest.filter((i) => y[i] === 0)
  const proportions: Rows = []
  ;[0.75, 0.25].forEach((p, b) => {
    const want = Math.round(p * 16)
    const picked = [...ones.splice(0, want), ...zeros.splice(0, 16 - want)]
    for (const i of picked) bags[i] = b
    const realised = picked.reduce((a, i) => a + y[i], 0) / Math.max(1, picked.length)
    proportions.push([1 - realised, realised])
  })
  return { x: data.x, labels: y, bags, proportions, test }
}

export type ActiveState = {
  t: number
  bags: Int32Array
  proportions: Rows
  /** LP-LLP's class-1 scores f_i. */
  scores: Float64Array
  labels: Int32Array
  /** Accuracy on the test points. */
  accuracy: number
  /** The points of the last query (empty at t = 0). */
  query: number[]
  /** US-Mass's seed point (−1 otherwise). */
  seed: number
  /** The oracle's answer: the share of class 1 in the last query (NaN at t = 0). */
  answer: number
  /** |f_i − ½| in the pool, Infinity elsewhere: what the next uncertainty query ranks. */
  uncertainty: Float64Array
  terminated: boolean
}

/**
 * Active learning with an LLP-oracle: state 0 fits LP-LLP (at most 300 steps) to the starting bags; each query builds
 * a bag of k pool points (US-LP: the k most uncertain; US-Mass: the most uncertain and the k − 1 pool points closest
 * to it under (I − αS)⁻¹; Random: k random pool points; US-Exact: the k most uncertain, answered with their labels as
 * k singleton bags), adds the oracle's answer as a bag and refits LP-LLP from scratch.
 */
export function* activeSteps(
  problem: ActiveProblem,
  o: { strategy: ActiveStrategy; bagSize: number; gamma: number; seed: string },
): Generator<ActiveState> {
  const { x, labels: y } = problem
  const n = y.length
  const test = new Set(problem.test)
  const graph = lpllpGraph(x, { gamma: o.gamma })
  const L = graph.propagation
  const fit = (
    bags: Int32Array,
    proportions: Rows,
    t: number,
    query: number[],
    seed: number,
    answer: number,
  ): ActiveState => {
    const s = lpllp(x, bags, proportions, { gamma: o.gamma }, 300, graph)
    const scores = Float64Array.from({ length: n }, (_, i) => s.scores[2 * i + 1])
    let hit = 0
    for (const i of test) if (s.labels[i] === y[i]) hit++
    const uncertainty = Float64Array.from(scores, (f, i) =>
      bags[i] < 0 && !test.has(i) ? Math.abs(f - 0.5) : Infinity,
    )
    const pool = uncertainty.filter((u) => u < Infinity).length
    return {
      t,
      bags,
      proportions,
      scores,
      labels: s.labels,
      accuracy: test.size ? hit / test.size : Number.NaN,
      query,
      seed,
      answer,
      uncertainty,
      terminated: pool === 0,
    }
  }
  let s = fit(Int32Array.from(problem.bags), problem.proportions, 0, [], -1, Number.NaN)
  yield s
  while (!s.terminated) {
    const poolIdx = Array.from({ length: n }, (_, i) => i).filter((i) => s.uncertainty[i] < Infinity)
    const k = Math.min(o.bagSize, poolIdx.length)
    const byUncertainty = [...poolIdx].sort((a, b) => s.uncertainty[a] - s.uncertainty[b] || a - b)
    let query: number[]
    let seedPoint = -1
    if (o.strategy === 'random') {
      const order = toFlat(permutation(keyOf(`lab/active/query/${o.seed}`, s.t), poolIdx.length))
      query = Array.from(order.slice(0, k), (r) => poolIdx[r])
    } else if (o.strategy === 'us-mass') {
      seedPoint = byUncertainty[0]
      const near = poolIdx
        .filter((j) => j !== seedPoint)
        .sort((a, b) => L[seedPoint * n + b] - L[seedPoint * n + a] || a - b)
      query = [seedPoint, ...near.slice(0, k - 1)]
    } else query = byUncertainty.slice(0, k)
    const bags = Int32Array.from(s.bags)
    const B = s.proportions.length
    const answer = query.reduce((a, i) => a + y[i], 0) / query.length
    let proportions: Rows
    if (o.strategy === 'us-exact') {
      proportions = [...s.proportions, ...query.map((i) => (y[i] === 1 ? [0, 1] : [1, 0]))]
      query.forEach((i, r) => (bags[i] = B + r))
    } else {
      proportions = [...s.proportions, [1 - answer, answer]]
      for (const i of query) bags[i] = B
    }
    s = fit(bags, proportions, s.t + 1, query, seedPoint, answer)
    yield s
  }
}

/** One run's states, step 0 and one per query (fewer when the pool empties); yields the share done. */
export function* activeRun(
  problem: ActiveProblem,
  o: { strategy: ActiveStrategy; bagSize: number; gamma: number; seed: string; queries: number },
): Generator<number, ActiveState[]> {
  const states: ActiveState[] = []
  for (const s of activeSteps(problem, o)) {
    states.push(s)
    yield states.length / (o.queries + 1)
    if (s.t >= o.queries) break
  }
  return states
}

export type ActiveCurves = { strategies: readonly ActiveStrategy[]; mean: number[][]; sd: number[][] }

/**
 * The paper's experiment: for each dataset the start of {@link activeProblem}, and every strategy run for `queries`
 * queries from it; mean and sample sd of the test accuracy after 0 … q queries, per strategy. Yields the share done.
 */
export function* activeCurves(
  datasets: readonly Points[],
  o: { bagSize: number; queries: number; gamma: number; seed: number },
): Generator<number, ActiveCurves> {
  const runs = ACTIVE_STRATEGIES.map(() => [] as number[][])
  const total = datasets.length * ACTIVE_STRATEGIES.length
  let done = 0
  for (const [d, data] of datasets.entries()) {
    const problem = activeProblem(`lab/active-curves/split/${o.seed}/${d}`, data)
    for (const [s, strategy] of ACTIVE_STRATEGIES.entries()) {
      const curve: number[] = []
      for (const st of activeSteps(problem, { strategy, bagSize: o.bagSize, gamma: o.gamma, seed: `${o.seed}/${d}` })) {
        curve.push(st.accuracy)
        if (st.t >= o.queries) break
      }
      while (curve.length < o.queries + 1) curve.push(curve[curve.length - 1])
      runs[s].push(curve)
      yield ++done / total
    }
  }
  const mean = runs.map((rs) =>
    Array.from({ length: o.queries + 1 }, (_, q) => rs.reduce((a, r) => a + r[q], 0) / rs.length),
  )
  const sd = runs.map((rs, s) =>
    Array.from({ length: o.queries + 1 }, (_, q) =>
      rs.length > 1 ? Math.sqrt(rs.reduce((a, r) => a + (r[q] - mean[s][q]) ** 2, 0) / (rs.length - 1)) : 0,
    ),
  )
  return { strategies: ACTIVE_STRATEGIES, mean, sd }
}

// ── LP-LLP against the proportion loss ────────────────────────────────────────────────────────────────────────────

export type LlpMethod = 'lpllp' | 'proportion-loss'

export type LlpComparison = {
  methods: readonly LlpMethod[]
  bagSizes: readonly number[]
  purities: readonly number[]
  /** mean[m][b][p]: mean accuracy over the datasets. */
  mean: number[][][]
  /** sd[m][b][p]: sample sd (0 with one dataset). */
  sd: number[][][]
}

/**
 * For each bag size and purity p, every dataset split into ⌈n/size⌉ bags whose class-1 share alternates p and 1 − p;
 * every method sees the same bags and labels every point (transductive). LP-LLP with γ, and the proportion loss:
 * omai's `labelProportionClassifier` (a softmax-linear model fitted so each bag's mean prediction matches its
 * proportions) on 100 random Fourier features of the RBF kernel with the same γ. Yields the share of cells done.
 */
export function* llpComparison(
  datasets: readonly Points[],
  o: {
    bagSizes: readonly number[]
    purities: readonly number[]
    methods: readonly LlpMethod[]
    gamma: number
    seed: number
  },
): Generator<number, LlpComparison> {
  const acc = o.methods.map(() => o.bagSizes.map(() => o.purities.map(() => [] as number[])))
  const total = datasets.length * o.bagSizes.length * o.purities.length
  let done = 0
  for (const [r, data] of datasets.entries())
    for (const [b, size] of o.bagSizes.entries())
      for (const [p, purity] of o.purities.entries()) {
        const n = data.y.length
        const B = Math.max(1, Math.ceil(n / size))
        const wanted = Array.from({ length: B }, (_, k) => {
          const q = k % 2 === 0 ? purity : 1 - purity
          return [1 - q, q]
        })
        const { bags, proportions } = bagsByProportion(`lab/llp/bags/${o.seed}/${r}/${b}/${p}`, data.y, wanted)
        o.methods.forEach((m, mi) => {
          let labels: ArrayLike<number>
          if (m === 'lpllp') labels = lpllp(data.x, bags, proportions, { gamma: o.gamma }).labels
          else {
            const features = randomFourierFeatures({
              inputDim: 2,
              nComponents: 100,
              kernel: rbfKernel({ lengthScale: 1 / Math.sqrt(2 * o.gamma) }),
              key: keyOf(`lab/llp/features/${o.seed}/${r}`),
            })
            const z = features.transform(data.x)
            const model = labelProportionClassifier({ l2: 1e-3 }).fit(bagData(z, Array.from(bags), { proportions }))
            labels = toFlat(model.predict(z))
          }
          acc[mi][b][p].push(accuracy(data.y, labels))
        })
        yield ++done / total
      }
  const mu = (v: number[]) => v.reduce((a, x) => a + x, 0) / v.length
  return {
    methods: o.methods,
    bagSizes: o.bagSizes,
    purities: o.purities,
    mean: acc.map((m) => m.map((b) => b.map(mu))),
    sd: acc.map((m) =>
      m.map((b) =>
        b.map((v) => (v.length > 1 ? Math.sqrt(v.reduce((a, x) => a + (x - mu(v)) ** 2, 0) / (v.length - 1)) : 0)),
      ),
    ),
  }
}
