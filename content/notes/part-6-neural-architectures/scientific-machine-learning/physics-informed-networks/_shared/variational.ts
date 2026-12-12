/**
 * Weak-form, energy and domain-decomposition losses for one problem with a material interface, composed from engine
 * calls: the steady diffusion equation −(k u′)′ = 1 on [0, 1] with u(0) = u(1) = 0 and a conductivity k that jumps from
 * k₁ to k₂ at x = s. Its solution has a kink at s: the flux k u′ is continuous there and u′ is not.
 *
 * Four networks are trained on it with the engine's `fit` (Adam, then L-BFGS), every one with the ends built in:
 *
 * - `strong`: the collocation residual k u″ + 1 of one network (a physics-informed network in strong form);
 * - `ritz`: the energy ∫ (½ k u′² − u) dx of one network (the deep Ritz method of E and Yu, 2018);
 * - `weak`: the residuals ∫ k u′ v′ dx − ∫ v dx against the test functions v_j = sin(jπx)/(jπ), j = 1, …, K (a
 *   variational physics-informed network, Kharazmi, Zhang and Karniadakis, 2019);
 * - `decomposed`: one network per material, each in strong form, joined by penalties on the jumps of u and of k u′ at
 *   s (a conservative physics-informed network, Jagtap, Kharazmi and Karniadakis, 2020).
 *
 * Integrals use Gauss–Legendre rules on [0, s] and [s, 1] (`gaussLegendre`), whose nodes are also the collocation
 * points; input derivatives are the engine's `partialDerivative`; the reference solution is closed form and the
 * finite-element baseline is `assemble1d` with `solveFem`.
 */
import { xy } from 'omai-engine/data'
import { assemble1d, femL2Error, partialDerivative, solveFem } from 'omai-engine/dynamics/pde'
import { fit, type FitPhase, mlp, Parallel, Tanh, type Module, type Params } from 'omai-engine/nn'
import { gaussLegendre } from 'omai-engine/numerics/quadrature'
import { adam } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import {
  add,
  fromStorage,
  item,
  matmul,
  mean,
  mul,
  square,
  sub,
  sum,
  type Tensor,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

/** The interface problem: its data, its solution and flux, and the limit a smooth single network reaches in strong form. */
export type InterfaceProblem = {
  readonly k1: number
  readonly k2: number
  readonly s: number
  readonly k: (x: number) => number
  readonly solution: (x: number) => number
  readonly flux: (x: number) => number
  /**
   * The C¹ function with u″ = −1/k on each side and zero ends: what the strong form of one smooth network converges to,
   * since a smooth network keeps u′ continuous where the solution keeps k u′ continuous.
   */
  readonly smoothLimit: (x: number) => number
}

/**
 * −(k u′)′ = 1 on [0, 1], u(0) = u(1) = 0, k = k₁ on [0, s) and k₂ on (s, 1]. The flux is k u′ = C − x, with C fixed by
 * u(1) = 0.
 */
export function interfaceProblem(k1: number, k2: number, s: number): InterfaceProblem {
  const C = ((s * s) / (2 * k1) + (1 - s * s) / (2 * k2)) / (s / k1 + (1 - s) / k2)
  const solution = (x: number) =>
    x <= s ? (C * x - (x * x) / 2) / k1 : (C * s - (s * s) / 2) / k1 + (C * (x - s) - (x * x - s * s) / 2) / k2
  // Smooth limit: u′ = D − G(x) with G = ∫₀ˣ 1/k, so u = Dx − H(x) with H = ∫₀ˣ G and D = H(1).
  const H = (x: number) =>
    x <= s ? (x * x) / (2 * k1) : (s * s) / (2 * k1) + (s / k1) * (x - s) + ((x - s) * (x - s)) / (2 * k2)
  const D = H(1)
  return {
    k1,
    k2,
    s,
    k: (x) => (x < s ? k1 : k2),
    solution,
    flux: (x) => C - x,
    smoothLimit: (x) => D * x - H(x),
  }
}

/** The four losses. */
export type VariationalMethod = 'strong' | 'ritz' | 'weak' | 'decomposed'
export const variationalMethods: readonly VariationalMethod[] = ['strong', 'ritz', 'weak', 'decomposed']

/** Options of {@link trainVariational}: plain data. */
export type VariationalOptions = {
  k1?: number
  k2?: number
  s?: number
  /** Hidden widths of each network (the decomposed method has two networks of this size). */
  hidden?: readonly number[]
  /** Gauss–Legendre points on each side of the interface. */
  points?: number
  /** Test functions of the weak form. */
  tests?: number
  /** Weight of the interface penalties of the decomposed method. */
  interfaceWeight?: number
  adamSteps?: number
  learningRate?: number
  lbfgsSteps?: number
  seed?: number
  /** Record the error every this many steps. */
  every?: number
  /** Points of the output grid. */
  grid?: number
}

/** One trained network: plain arrays, so a worker can send it. */
export type VariationalRun = {
  method: VariationalMethod
  xs: number[]
  u: number[]
  /** k u′ on the grid; at s the left value. */
  flux: number[]
  steps: number[]
  /** Relative L2 error on the grid at those steps. */
  error: number[]
  status: string
}

const column = (v: readonly number[]): Tensor => fromStorage(Float64Array.from(v), [v.length, 1], 'float64')
const matrix = (v: readonly number[], rows: number, cols: number): Tensor =>
  fromStorage(Float64Array.from(v), [rows, cols], 'float64')

/** Gauss–Legendre nodes and weights mapped onto [a, b]. */
function rule(n: number, a: number, b: number): { x: number[]; w: number[] } {
  const { nodes, weights } = gaussLegendre(n)
  const half = (b - a) / 2
  return { x: toFlat(nodes).map((t) => a + half * (t + 1)), w: toFlat(weights).map((w) => half * w) }
}

/**
 * Train one network on the interface problem with the chosen loss and return its solution and flux on a grid and its
 * relative L2 error during training. Deterministic in `seed`; every method starts from the same weights.
 */
export function trainVariational(method: VariationalMethod, options: VariationalOptions = {}): VariationalRun {
  const o = {
    k1: 1,
    k2: 10,
    s: 0.5,
    hidden: [16, 16] as readonly number[],
    points: 24,
    tests: 16,
    interfaceWeight: 10,
    adamSteps: 500,
    learningRate: 0.01,
    lbfgsSteps: 200,
    seed: 0,
    every: 10,
    grid: 201,
    ...options,
  }
  const problem = interfaceProblem(o.k1, o.k2, o.s)
  const { s, k1, k2 } = problem
  const make = (branch: number) =>
    mlp([1, ...o.hidden, 1], { activation: () => new Tanh(), key: keyFromPath(o.seed, 'variational', branch) })
  const left = make(0)
  const right = make(1)
  const model: Module = method === 'decomposed' ? new Parallel([left, right], 'concat', 1) : left

  // The networks see their interval mapped onto [−1, 1]; the ends are built in by a factor that vanishes there.
  const scaled = (X: Value, a: number, b: number) => sub(mul(X, 2 / (b - a)), (a + b) / (b - a))
  const single = (p: Params) => (X: Value) => mul(mul(X, sub(1, X)), left.apply(p, scaled(X, 0, 1)))
  const leftField = (p: Params) => (X: Value) => mul(X, left.apply(p['0'] as Params, scaled(X, 0, s)))
  const rightField = (p: Params) => (X: Value) => mul(sub(1, X), right.apply(p['1'] as Params, scaled(X, s, 1)))

  // Quadrature (and collocation) points on each side of the interface.
  const L = rule(o.points, 0, s)
  const R = rule(o.points, s, 1)
  const xsAll = [...L.x, ...R.x]
  const wAll = [...L.w, ...R.w]
  const kAll = [...L.x.map(() => k1), ...R.x.map(() => k2)]
  const X = column(xsAll)
  const XL = column(L.x)
  const XR = column(R.x)
  const K = column(kAll)
  const W = column(wAll)
  const Xs = column([s])
  // Weak form: B[j, i] = w_i cos(jπx_i) (the test functions' slopes) and b_j = Σ w_i sin(jπx_i)/(jπ).
  const J = o.tests
  const slopes: number[] = []
  const loads: number[] = []
  for (let j = 1; j <= J; j++) {
    xsAll.forEach((x, i) => slopes.push(wAll[i] * Math.cos(j * Math.PI * x)))
    loads.push(xsAll.reduce((acc, x, i) => acc + (wAll[i] * Math.sin(j * Math.PI * x)) / (j * Math.PI), 0))
  }
  const B = matrix(slopes, J, xsAll.length)
  const b = column(loads)

  const objective = (p: Params): Value => {
    if (method === 'decomposed') {
      const uL = leftField(p)
      const uR = rightField(p)
      const rL = add(mul(k1, partialDerivative(uL, 0, 2)(XL)), 1)
      const rR = add(mul(k2, partialDerivative(uR, 0, 2)(XR)), 1)
      const jump = sub(uL(Xs), uR(Xs))
      const fluxJump = sub(mul(k1, partialDerivative(uL, 0, 1)(Xs)), mul(k2, partialDerivative(uR, 0, 1)(Xs)))
      const penalty = mul(o.interfaceWeight, add(mean(square(jump)), mean(square(fluxJump))))
      return add(add(mean(square(rL)), mean(square(rR))), penalty)
    }
    const u = single(p)
    if (method === 'strong') return mean(square(add(mul(K, partialDerivative(u, 0, 2)(X)), 1)))
    const du = partialDerivative(u, 0, 1)(X)
    if (method === 'ritz') return sum(mul(W, sub(mul(0.5, mul(K, square(du))), u(X))))
    return sum(square(sub(matmul(B, mul(K, du)), b)))
  }

  // Output grid with the solution and the flux.
  const xs = Array.from({ length: o.grid }, (_, i) => i / (o.grid - 1))
  const exact = xs.map(problem.solution)
  const exactNorm = Math.hypot(...exact)
  const G = column(xs)
  const leftOf = xs.map((x) => x <= s)
  const evaluate = (p: Params): { u: number[]; flux: number[] } => {
    if (method === 'decomposed') {
      const uL = leftField(p)
      const uR = rightField(p)
      const a = toFlat(uL(G))
      const c = toFlat(uR(G))
      const da = toFlat(partialDerivative(uL, 0, 1)(G))
      const dc = toFlat(partialDerivative(uR, 0, 1)(G))
      return {
        u: xs.map((_, i) => (leftOf[i] ? a[i] : c[i])),
        flux: xs.map((_, i) => (leftOf[i] ? k1 * da[i] : k2 * dc[i])),
      }
    }
    const u = single(p)
    const du = toFlat(partialDerivative(u, 0, 1)(G))
    return { u: toFlat(u(G)), flux: du.map((d, i) => (leftOf[i] ? k1 : k2) * d) }
  }
  const relativeError = (u: readonly number[]) => Math.hypot(...u.map((v, i) => v - exact[i])) / exactNorm

  const phases: FitPhase[] = [
    ...(o.adamSteps > 0
      ? [{ name: 'adam', optimizer: adam({ learningRate: o.learningRate }), steps: o.adamSteps }]
      : []),
    ...(o.lbfgsSteps > 0 ? [{ name: 'lbfgs', lbfgs: { gradTol: 1e-10, ftol: 0 }, steps: o.lbfgsSteps }] : []),
  ]
  if (phases.length === 0) {
    const start = evaluate(model.params)
    return { method, xs, ...start, steps: [0], error: [relativeError(start.u)], status: 'untrained' }
  }
  const result = fit(model, xy([[0]], [[0]]), {
    objective: (p) => objective(p),
    phases,
    key: keyFromPath(o.seed, 'variational', 'fit'),
    readouts: { error: { every: o.every, read: (p) => relativeError(evaluate(p).u) } },
  })
  const final = evaluate(result.params)
  const records = result.readouts.error ?? []
  return {
    method,
    xs,
    u: final.u,
    flux: final.flux,
    steps: records.map((r) => r.step),
    error: records.map((r) => (typeof r.value === 'number' ? r.value : item(r.value))),
    status: result.status,
  }
}

/** The classical baseline: linear finite elements on a uniform mesh with s added as a node, and its relative L2 error. */
export function interfaceFem(k1: number, k2: number, s: number, elements: number) {
  const problem = interfaceProblem(k1, k2, s)
  const mesh = Array.from({ length: elements + 1 }, (_, i) => i / elements)
  if (!mesh.some((x) => Math.abs(x - s) < 1e-9)) mesh.push(s)
  mesh.sort((a, c) => a - c)
  const system = assemble1d(mesh, { k: (x) => problem.k(x), f: 1 })
  const u = solveFem(system)
  const norm = femL2Error(system, new Float64Array(system.size), problem.solution)
  return { nodes: Array.from(system.nodes), u: toFlat(u), error: femL2Error(system, u, problem.solution) / norm }
}
