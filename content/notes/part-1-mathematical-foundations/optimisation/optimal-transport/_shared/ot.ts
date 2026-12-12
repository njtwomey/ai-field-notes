import { jensenShannonDivergence, relativeEntropy, totalVariation } from 'omai-engine/information'
import { klDiv as klDivElementwise } from 'omai-engine/numerics/special'
import { emd, linearSumAssignment, sinkhorn as omaiSinkhorn, wasserstein1d } from 'omai-engine/optim'
import {
  abs,
  div,
  exp,
  item,
  mul,
  outer,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from 'omai-engine/tensor'

export type Pt = [number, number]

/** Cost matrix C[i][j] = |x_i - y_j|^p for points in the plane (Euclidean norm). */
export function costMatrix(xs: Pt[], ys: Pt[], p = 2): number[][] {
  return xs.map(([a, b]) => ys.map(([c, d]) => Math.hypot(a - c, b - d) ** p))
}

/**
 * Exact assignment for a square cost matrix (the Hungarian algorithm, omai's linearSumAssignment). Returns col[i], the
 * column assigned to row i. With uniform weights on equal numbers of points this is an optimal transport plan.
 */
export function hungarian(C: number[][]): number[] {
  return Array.from(linearSumAssignment(C).colInd)
}

export type SinkhornResult = {
  /** The plan P = diag(e^{f/ε}) K diag(e^{g/ε}). */
  P: number[][]
  f: number[]
  g: number[]
  /** Transport cost ⟨C, P⟩. */
  cost: number
  /** Entropic objective ⟨C, P⟩ + ε KL(P | a bᵀ), the regularised OT value. */
  value: number
  /** Dual value aᵀf + bᵀg. Column sums are exact after the last update, so this is the dual objective D(f, g). */
  dual: number
  /** L1 error of the row marginal after the last (column) update. */
  marginalError: number
}

/**
 * Sinkhorn iterations in the log domain, backed by omai's optim.sinkhorn. The fields keep the conventions this helper
 * has always had: potentials relative to the product measure a bᵀ, each iteration updating f and then g (so the column
 * sums are exact and the row sums carry the error), and zero iterations giving the plan a bᵀ ∘ exp(−C/ε).
 */
export function sinkhorn(a: number[], b: number[], C: number[][], eps: number, iters: number, tol = 0): SinkhornResult {
  const cost = tensor(C)
  const product = outer(a, b)
  let plan: Value
  let f: number[]
  let g: number[]
  if (iters <= 0) {
    plan = mul(product, exp(div(cost, -eps)))
    f = a.map(() => 0)
    g = b.map(() => 0)
  } else {
    // omai updates the column potential first; on the transposed problem its first update is that of the rows, f.
    const res = omaiSinkhorn(b, a, transpose(cost), eps, { maxIterations: iters, tol: tol > 0 ? tol : 1e-9 })
    plan = transpose(res.plan)
    // omai's potentials give P = exp((f + g − C)/ε); relative to a bᵀ they shift by ε log a and ε log b.
    f = toFlat(res.g).map((v, i) => v - eps * Math.log(a[i]))
    g = toFlat(res.f).map((v, j) => v - eps * Math.log(b[j]))
  }
  const transportCost = item(sum(mul(plan, cost)))
  return {
    P: toArray(plan) as number[][],
    f,
    g,
    cost: transportCost,
    // ⟨C, P⟩ + ε KL(P ‖ a bᵀ), with the generalised KL Σ (P log(P/Q) − P + Q).
    value: transportCost + eps * item(sum(klDivElementwise(plan, product))),
    dual: a.reduce((s, ai, i) => s + ai * f[i], 0) + b.reduce((s, bj, j) => s + bj * g[j], 0),
    marginalError: item(sum(abs(sub(sum(plan, 1), a)))),
  }
}

/**
 * Exact optimal plan between two histograms on the same sorted 1-D grid: the monotone (north-west corner) plan, which
 * is the unique optimum for the squared distance between grid indices, solved by omai's optim.emd.
 */
export function monotonePlan(a: number[], b: number[]): { i: number; j: number; mass: number }[] {
  const squared = a.map((_, i) => b.map((_, j) => (i - j) ** 2))
  const plan = toArray(emd(a, b, squared).plan) as number[][]
  // Drop the round-off the simplex leaves in cells off the staircase.
  const floor = 1e-12 * a.reduce((s, x) => s + x, 0)
  return plan.flatMap((row, i) => row.flatMap((mass, j) => (mass > floor ? [{ i, j, mass }] : [])))
}

/** Empirical W_p^p between two equal-size 1-D samples, backed by omai's optim.wasserstein1d. */
export function wass1dSamples(x: number[], y: number[], p = 2): number {
  return item(wasserstein1d(x, y, { p })) ** p
}

export const normalise = (w: number[]) => {
  const s = w.reduce((t, x) => t + x, 0)
  return w.map((x) => x / s)
}

/** KL(p ‖ q) in nats; Infinity when p puts mass where q has none. */
export function klDiv(p: number[], q: number[]): number {
  return item(relativeEntropy(p, q, { normalise: false }))
}

export function jsDiv(p: number[], q: number[]): number {
  return item(jensenShannonDivergence(p, q, { normalise: false }))
}

export function tvDist(p: number[], q: number[]): number {
  return item(totalVariation(p, q, { normalise: false }))
}
