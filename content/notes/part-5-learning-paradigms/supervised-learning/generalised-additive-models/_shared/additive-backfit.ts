/**
 * Backfitting of a two-term additive model on engine calls, recorded cycle by cycle for the figure: the engine's
 * `backfittingAlgorithm` at fixed smoothing parameters, beside the joint penalised fit (`fitGam`) it converges to.
 */
import { pearson } from 'omai-engine/stats'
import {
  GAM_DEFAULTS,
  backfittingAlgorithm,
  evaluateDesign,
  fitGam,
  gamProblem,
  s,
  type GamHyper,
} from 'omai-engine/gam'
import { ndtr } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export const TRUE_EFFECTS: readonly [(x: number) => number, (x: number) => number] = [
  (x) => Math.sin(2 * Math.PI * x),
  (x) => 4 * (x - 0.5) ** 2,
]

/**
 * n points of y = 1 + sin(2πx₁) + 4(x₂ − ½)² + noise. The inputs are correlated standard normals mapped to [0, 1], so
 * rho sets how far x₂ is predictable from x₁ (concurvity).
 */
export function simulateTwoTerm(seed: number, rho: number, n: number, noise: number) {
  const r = new Generator(keyFromPath(0, seed))
  const z = Array.from({ length: n }, () => [item(r.normal([])), item(r.normal([]))])
  const x1 = z.map(([a]) => item(ndtr(a)))
  const x2 = z.map(([a, b]) => item(ndtr(rho * a + Math.sqrt(1 - rho * rho) * b)))
  const eps = Array.from({ length: n }, () => item(r.normal([])))
  const y = x1.map((a, i) => 1 + TRUE_EFFECTS[0](a) + TRUE_EFFECTS[1](x2[i]) + noise * eps[i])
  return { x: x1.map((a, i) => [a, x2[i]]), x1, x2, y, corr: pearson(x1, x2).statistic }
}

export type Cycle = {
  /** The coefficients after the cycle: the intercept, then the terms' blocks. */
  readonly beta: readonly number[]
  /** The largest change of the linear predictor in the cycle. */
  readonly change: number
  readonly converged: boolean
}

export type BackfitTrace = {
  readonly cycles: readonly Cycle[]
  /** The first cycle after which the change is within tolerance (0 when it never is). */
  readonly convergedAt: number
  /** The joint penalised solution at the same smoothing parameters. */
  readonly joint: readonly number[]
  readonly edfTerms: readonly number[]
  /** Each term's columns in the design. */
  readonly columns: readonly (readonly number[])[]
  /** The design rows at the data, row-major [n, p]. */
  readonly X: Float64Array
  readonly p: number
  /** Evaluate the design at new rows (each row holds both covariates). */
  readonly rowsAt: (x: readonly (readonly number[])[]) => Float64Array
}

/** Run up to maxCycles cycles of backfitting with cubic regression splines of dimension k at smoothing parameter lambda. */
export function backfitTrace(
  x: readonly (readonly number[])[],
  y: readonly number[],
  k: number,
  lambda: number,
  maxCycles: number,
): BackfitTrace {
  const hyper: GamHyper = {
    ...GAM_DEFAULTS,
    terms: [s(0, { k }), s(1, { k })],
    method: 'fixed',
    sp: [lambda, lambda],
    tol: 1e-6,
  }
  const problem = gamProblem(
    x.map((r) => [...r]),
    [...y],
    hyper,
  )
  const cycles: Cycle[] = []
  // The first state is the start (no cycle yet); the engine stops early once converged, so the last cycle repeats.
  for (const { state } of iterate(backfittingAlgorithm(problem, hyper), { maxSteps: maxCycles }))
    if (state.cycle > 0) cycles.push({ beta: state.beta, change: state.change, converged: state.converged })
  while (cycles.length < maxCycles) cycles.push(cycles[cycles.length - 1])
  const joint = fitGam(problem, hyper).state
  const { design } = problem
  return {
    cycles,
    convergedAt: cycles.findIndex((c) => c.converged) + 1,
    joint: joint.beta,
    edfTerms: joint.edfTerms,
    columns: design.terms.map((t) => Array.from({ length: t.width }, (_, j) => t.offset + j)),
    X: design.X,
    p: design.p,
    rowsAt: (rows) =>
      evaluateDesign(
        design,
        rows.map((r) => [...r]),
      ).X,
  }
}

/** The partial effect of one term, X[:, columns] beta[columns], at the m rows of a row-major design. */
export function termEffect(X: Float64Array, p: number, columns: readonly number[], beta: readonly number[]): number[] {
  const m = X.length / p
  return Array.from({ length: m }, (_, i) => columns.reduce((acc, j) => acc + X[i * p + j] * beta[j], 0))
}
