/**
 * One penalised cubic regression spline on engine calls, for the smoothing-parameter figure: the design and penalty
 * are built once per data set, and each smoothing parameter costs one penalised solve. The criteria are the engine's
 * GCV and REML scores; leave-one-out cross-validation is read from the same solve through the leverages.
 */
import {
  assemblePenalty,
  buildDesign,
  evaluateDesign,
  gcvScore,
  gram,
  hessianSolve,
  penaltyStructure,
  remlScore,
  s,
  solvePenalised,
  type GamDesign,
  type Gram,
  type PenaltyStructure,
} from 'omai-engine/gam'

export type SplineProblem = {
  readonly design: GamDesign
  readonly structure: PenaltyStructure
  readonly g: Gram
  readonly y: readonly number[]
}

/** A cubic regression spline of dimension k (the intercept included) on one covariate, Gaussian errors. */
export function splineProblem(x: readonly number[], y: readonly number[], k: number): SplineProblem {
  const n = x.length
  const design = buildDesign(
    x.map((v) => [v]),
    [s(0, { basis: 'cr', k })],
  )
  const g = gram(design.X, n, design.p, new Float64Array(n).fill(1), Float64Array.from(y))
  return { design, structure: penaltyStructure(design), g, y }
}

const solveAt = (sp: SplineProblem, log10Lambda: number) => {
  const logLambda = [log10Lambda * Math.LN10]
  return { logLambda, sol: solvePenalised(sp.g, assemblePenalty(sp.structure, logLambda)) }
}

export type Criteria = { gcv: number; reml: number; cv: number; edf: number }

/**
 * GCV (with the degrees of freedom counted gamma times), REML with the scale profiled out, and exact leave-one-out
 * cross-validation (y_i - yhat_i)/(1 - A_ii), at one value of log10 lambda.
 */
export function criteriaAt(sp: SplineProblem, log10Lambda: number, gamma = 1): Criteria {
  const { logLambda, sol } = solveAt(sp, log10Lambda)
  const { n, p, X } = sp.g
  let cv = 0
  for (let i = 0; i < n; i++) {
    const row = X.subarray(i * p, (i + 1) * p)
    const v = hessianSolve(sol, row)
    let h = 0
    for (let j = 0; j < p; j++) h += row[j] * v[j]
    cv += ((sp.y[i] - sol.eta[i]) / (1 - h)) ** 2
  }
  return {
    gcv: gcvScore(sol, n, gamma),
    reml: remlScore(sol, { n, scale: undefined, structure: sp.structure, logLambda }),
    cv: cv / n,
    edf: sol.edfTotal,
  }
}

/** The fitted curve at new points and the effective degrees of freedom, at one value of log10 lambda. */
export function fitAt(sp: SplineProblem, log10Lambda: number, at: readonly number[]): { curve: number[]; edf: number } {
  const { sol } = solveAt(sp, log10Lambda)
  const { X, n } = evaluateDesign(
    sp.design,
    at.map((v) => [v]),
  )
  const p = sp.design.p
  const curve = Array.from({ length: n }, (_, i) => {
    let v = 0
    for (let j = 0; j < p; j++) v += X[i * p + j] * sol.beta[j]
    return v
  })
  return { curve, edf: sol.edfTotal }
}
