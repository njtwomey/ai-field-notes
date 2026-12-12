/**
 * The low-density separation methods of the chapter's figures, composed from engine calls: the density-sensitive
 * ρ-path distance (Chapelle and Zien 2005, §2.1.2) by Dijkstra on the full graph of the points, entropy minimisation
 * for a multinomial logistic model on fixed features (Grandvalet and Bengio 2005, eq. 6) along a path of weights λ,
 * and the ∇TSVM continuation (Chapelle and Zien 2005, §2.2), each objective minimised by the engine's L-BFGS.
 */
import { dijkstra, graph } from 'omai-engine/graph'
import { cdist } from 'omai-engine/numerics/geometry'
import { lbfgs } from 'omai-engine/optim'
import {
  add,
  exp,
  logSoftmax,
  matmul,
  maximum,
  mean,
  mul,
  neg,
  softmax,
  square,
  sub,
  sum,
  takeAlongAxis,
  tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'
import { symmetricSigmoidOf } from './losses'

// ---------------------------------------------------------------------------------------------------------------------
// The ρ-path distance

/** The cost e^(ρd) − 1 of an edge of length d (just d at ρ = 0). */
const edgeCost = (d: number, rho: number) => (rho === 0 ? d : Math.expm1(rho * d))
/** The distance ln(1 + S)/ρ of a path cost S (just S at ρ = 0). */
const pathDistance = (cost: number, rho: number) => (rho === 0 ? cost : Math.log1p(cost) / rho)

/** ρ-path distances from a few sources to every point, with the path costs and each point's predecessor. */
export interface RhoPaths {
  readonly rho: number
  readonly distances: Float64Array[]
  readonly costs: Float64Array[]
  readonly predecessors: Int32Array[]
}

/** The Euclidean lengths of every pair of points, row-major n × n; compute once per data set. */
export function pairLengths(points: number[][]): Float64Array {
  return Float64Array.from(toFlat(cdist(points, points)))
}

/**
 * The ρ-path distance from each source to every point on the full graph of the points: an edge of length d costs
 * e^(ρd) − 1, a path the sum of its edge costs, and the distance is ln(1 + cheapest cost)/ρ (Dijkstra).
 */
export function rhoPathDistances(lengths: Float64Array, sources: readonly number[], rho: number): RhoPaths {
  const n = Math.round(Math.sqrt(lengths.length))
  const edges: [number, number, number][] = []
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) edges.push([i, j, edgeCost(lengths[i * n + j], rho)])
  const g = graph(edges, { nodes: n })
  const runs = sources.map((s) => dijkstra(g, s))
  const costs = runs.map((r) => Float64Array.from(r.distance))
  return {
    rho,
    costs,
    distances: costs.map((c) => c.map((v) => pathDistance(v, rho))),
    predecessors: runs.map((r) => Int32Array.from(r.predecessor)),
  }
}

/**
 * The ρ-path distances from the sources to new query points, each joined to every point by one more edge: the
 * cheapest (edge cost + that point's path cost), and the point through which the path enters.
 */
export function rhoPathExtend(points: number[][], queries: number[][], paths: RhoPaths) {
  const d = toFlat(cdist(queries, points))
  const n = points.length
  return {
    distances: paths.costs.map((c) =>
      Float64Array.from(queries, (_, q) => {
        let best = Infinity
        for (let j = 0; j < n; j++) best = Math.min(best, edgeCost(d[q * n + j], paths.rho) + c[j])
        return pathDistance(best, paths.rho)
      }),
    ),
    entry: paths.costs.map((c) =>
      Int32Array.from(queries, (_, q) => {
        let best = Infinity
        let at = -1
        for (let j = 0; j < n; j++) {
          const v = edgeCost(d[q * n + j], paths.rho) + c[j]
          if (v < best) {
            best = v
            at = j
          }
        }
        return at
      }),
    ),
  }
}

/** The nodes of the cheapest path from source number `s` to `target`, source first (empty when unreachable). */
export function rhoPathNodes(paths: RhoPaths, s: number, target: number): number[] {
  const pred = paths.predecessors[s]
  if (!pred || target < 0 || !Number.isFinite(paths.costs[s]?.[target] ?? Infinity)) return []
  const out = [target]
  for (let v = pred[target]; v >= 0; v = pred[v]) out.push(v)
  return out.reverse()
}

// ---------------------------------------------------------------------------------------------------------------------
// Entropy minimisation

/** A semi-supervised classification problem on fixed features. */
export interface FeatureProblem {
  readonly labelled: number[][]
  readonly labels: readonly number[]
  readonly unlabelled: number[][]
  readonly classes: number
}

/** A multinomial logistic model on features: W (d × K) and b (K). */
export interface SoftmaxModel {
  readonly W: number[][]
  readonly b: number[]
}

/** One fit of the entropy-regularised model and the parts of its objective. */
export interface EntropyFit extends SoftmaxModel {
  readonly lambda: number
  readonly objective: number
  /** The mean labelled cross-entropy (nats). */
  readonly crossEntropy: number
  /** The mean entropy of the unlabelled predictions (nats). */
  readonly entropy: number
  readonly steps: number
  readonly converged: boolean
}

const logitsOf = (x: Value, W: Value, b: Value) => add(matmul(x, W), b)

/** The class probabilities of feature rows under a model, row-major n × K. */
export function softmaxProbabilities(rows: number[][], model: SoftmaxModel): Float64Array {
  if (rows.length === 0) return new Float64Array(0)
  return Float64Array.from(toFlat(softmax(logitsOf(tensor(rows), tensor(model.W), tensor(model.b)), -1)))
}

/**
 * Entropy minimisation along an increasing list of weights λ, each fit started from the previous one (the first from
 * zeros): J = mean labelled cross-entropy + λ mean unlabelled entropy + (γ/2)‖W‖² (bias not penalised), minimised by
 * L-BFGS.
 */
export function entropyMinimisationPath(
  problem: FeatureProblem,
  options: { lambdas: readonly number[]; l2: number; maxSteps?: number; tolerance?: number },
): EntropyFit[] {
  const d = problem.labelled[0]?.length ?? 0
  const K = problem.classes
  const xl = tensor(problem.labelled)
  const xu = tensor(problem.unlabelled)
  const y = tensor(
    problem.labels.map((c) => [c]),
    { dtype: 'int32' },
  )
  const parts = (W: Value, b: Value) => {
    const ce = neg(mean(takeAlongAxis(logSoftmax(logitsOf(xl, W, b), -1), y, 1)))
    const lu = logSoftmax(logitsOf(xu, W, b), -1)
    const entropy = neg(mean(sum(mul(exp(lu), lu), 1)))
    return { ce, entropy, decay: mul(sum(square(W)), options.l2 / 2) }
  }
  let start = { W: Array.from({ length: d }, () => new Array<number>(K).fill(0)), b: new Array<number>(K).fill(0) }
  return options.lambdas.map((lambda) => {
    const r = lbfgs(
      (p) => {
        const { W, b } = p as { W: Value; b: Value }
        const q = parts(W, b)
        return add(add(q.ce, mul(q.entropy, lambda)), q.decay)
      },
      start,
      { maxIterations: options.maxSteps ?? 300, gradTol: options.tolerance ?? 1e-6 },
    )
    const x = r.x as { W: Value; b: Value }
    const model = { W: toArray(x.W) as number[][], b: toFlat(x.b) }
    start = model
    const q = parts(tensor(model.W), tensor(model.b))
    return {
      ...model,
      lambda,
      objective: r.fun,
      crossEntropy: toFlat(q.ce)[0],
      entropy: toFlat(q.entropy)[0],
      steps: r.steps,
      converged: r.converged,
    }
  })
}

// ---------------------------------------------------------------------------------------------------------------------
// The transductive SVM

/** A transductive SVM problem on fixed features, labels ±1. */
export interface TsvmProblem {
  readonly labelled: number[][]
  readonly labels: readonly number[]
  readonly unlabelled: number[][]
}

/** One solution of the TSVM objective. */
export interface TsvmSolution {
  readonly Cstar: number
  readonly weights: number[]
  readonly bias: number
  readonly objective: number
  readonly labelledLoss: number
  readonly unlabelledLoss: number
  readonly unlabelledOutputs: number[]
  readonly steps: number
  readonly converged: boolean
}

/** The decision values wᵀφ(x) + b of feature rows. */
export function tsvmDecision(rows: number[][], s: Pick<TsvmSolution, 'weights' | 'bias'>): number[] {
  return rows.map((r) => r.reduce((a, v, j) => a + v * (s.weights[j] ?? 0), s.bias))
}

/**
 * Minimises ½‖w‖² + C Σ max(0, 1 − yᵢ f(xᵢ))² + C* Σ exp(−s f(xⱼ)²) by L-BFGS from `start` (zeros by default). With a
 * numeric `balance` r (default the mean labelled label) the bias is b = r − wᵀφ̄_U, so the mean unlabelled output is r;
 * `balance: null` frees the bias (unpenalised).
 */
export function tsvmFit(
  problem: TsvmProblem,
  options: {
    C: number
    Cstar: number
    sharpness?: number
    balance?: number | null
    start?: readonly number[]
    maxSteps?: number
    tolerance?: number
  },
): TsvmSolution {
  const d = problem.labelled[0]?.length ?? 0
  const s = options.sharpness ?? 3
  const xl = tensor(problem.labelled)
  const xu = tensor(problem.unlabelled.length > 0 ? problem.unlabelled : [new Array<number>(d).fill(0)])
  const yl = tensor(problem.labels)
  const r =
    options.balance === null
      ? null
      : (options.balance ?? problem.labels.reduce((a, v) => a + v, 0) / problem.labels.length)
  const meanU = problem.unlabelled.length
    ? Array.from(
        { length: d },
        (_, j) => problem.unlabelled.reduce((a, row) => a + row[j], 0) / problem.unlabelled.length,
      )
    : new Array<number>(d).fill(0)
  const biasOf = (w: Value, b: Value | null) => (r === null ? (b as Value) : sub(r, sum(mul(w, tensor(meanU)))))
  const parts = (w: Value, b: Value | null) => {
    const bias = biasOf(w, b)
    const fl = add(matmul(xl, w), bias)
    const fu = add(matmul(xu, w), bias)
    const hinge = sum(square(maximum(sub(1, mul(yl, fl)), 0)))
    const bump = problem.unlabelled.length ? sum(symmetricSigmoidOf(fu, s)) : tensor(0)
    return { bias, fu, hinge, bump, norm: mul(sum(square(w)), 0.5) }
  }
  const total = (q: ReturnType<typeof parts>) => add(add(q.norm, mul(q.hinge, options.C)), mul(q.bump, options.Cstar))
  const w0 = [...(options.start ?? new Array<number>(d).fill(0))].slice(0, d)
  const x0 = r === null ? { w: w0, b: [options.start?.[d] ?? 0] } : { w: w0 }
  const res = lbfgs(
    (p) => {
      const v = p as { w: Value; b?: Value }
      return total(parts(v.w, r === null ? sum(v.b as Value) : null))
    },
    x0,
    { maxIterations: options.maxSteps ?? 500, gradTol: options.tolerance ?? 1e-6 },
  )
  const xr = res.x as { w: Value; b?: Value }
  const w = tensor(toFlat(xr.w))
  const q = parts(w, r === null ? tensor(toFlat(xr.b as Value)[0]) : null)
  return {
    Cstar: options.Cstar,
    weights: toFlat(w),
    bias: toFlat(q.bias)[0],
    objective: toFlat(total(q))[0],
    labelledLoss: toFlat(q.hinge)[0],
    unlabelledLoss: toFlat(q.bump)[0],
    unlabelledOutputs: problem.unlabelled.length ? toFlat(q.fu) : [],
    steps: res.steps,
    converged: res.converged,
  }
}

/**
 * The ∇TSVM continuation: stage k = 0, …, K minimises the balanced objective with C*_k = 2^(k − K) C*, from stage
 * k − 1's weights (stage 0 from zeros).
 */
export function tsvmStages(
  problem: TsvmProblem,
  options: { C: number; Cstar: number; doublings?: number; sharpness?: number; balance?: number },
): TsvmSolution[] {
  const K = options.doublings ?? 10
  const out: TsvmSolution[] = []
  let start: number[] | undefined
  for (let k = 0; k <= K; k++) {
    const sol = tsvmFit(problem, {
      C: options.C,
      Cstar: options.Cstar * 2 ** (k - K),
      ...(options.sharpness === undefined ? {} : { sharpness: options.sharpness }),
      ...(options.balance === undefined ? {} : { balance: options.balance }),
      ...(start === undefined ? {} : { start }),
    })
    out.push(sol)
    start = sol.weights
  }
  return out
}
