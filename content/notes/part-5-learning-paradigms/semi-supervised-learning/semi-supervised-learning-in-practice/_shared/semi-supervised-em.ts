/**
 * Semi-supervised expectation-maximisation for Gaussian classes (Nigam et al., 2000; Cozman, Cohen and Cirelo, 2003),
 * composed from the engine's mixture pieces: one Gaussian per class, fitted to labelled and unlabelled rows together.
 * A labelled row's responsibilities are clamped to its class; an unlabelled row's are its posterior class
 * probabilities (`componentLogDensities`, `normaliseLogDensities`). The M-step (`gaussianMStep`) weights every
 * unlabelled row by λ ∈ [0, 1] (EM-λ), so the objective
 *
 *   Σ_L log π_y N(x | μ_y, Σ_y) + λ Σ_U log Σ_k π_k N(x | μ_k, Σ_k)
 *
 * never decreases. State 0 is the fit to the labelled rows alone (an M-step on them); λ = 0 keeps it. Variances are
 * raised to at least `varianceFloor`, so a class with one or two labels keeps a proper density. The engine's
 * `gaussianEmAlgorithm` is unsupervised (no clamped rows, no λ, no start from the labels).
 */
import { matrixView } from 'omai-engine/learn'
import { componentLogDensities, gaussianMStep, normaliseLogDensities } from 'omai-engine/mixture'

/** The data of a fit: rows, and a class 0, …, K − 1 per row or −1 for an unlabelled one. */
export interface SemiSupervisedProblem {
  readonly x: readonly (readonly number[])[]
  readonly labels: readonly number[]
  readonly classes: number
}

/** Options of {@link semiSupervisedEm}. */
export interface SemiSupervisedEmOptions {
  /** The covariance of each class (default `diag`). */
  readonly covariance?: 'diag' | 'full'
  /** The weight λ of each unlabelled row (default 1; 0 gives the labelled-only fit). */
  readonly unlabelledWeight?: number
  /** Added to every variance in each M-step (default 0). */
  readonly regularisation?: number
  /** Every variance is raised to at least this (default 0). */
  readonly varianceFloor?: number
  /** Converged when the per-row objective changes by less than this (default 1e-7). */
  readonly tolerance?: number
}

/** One EM state: class priors, means and covariances, the per-row objective and whether it has converged. */
export interface SemiSupervisedEmState {
  readonly t: number
  readonly weights: number[]
  readonly means: number[][]
  readonly covariances: number[][][]
  readonly objective: number
  readonly converged: boolean
}

/**
 * Every EM state from the labelled-only fit (state 0) until the objective settles or `maxSteps` steps are done. Each
 * step is an M-step on the current responsibilities followed by an E-step. Throws when a class has no label.
 */
export function semiSupervisedEm(
  problem: SemiSupervisedProblem,
  options: SemiSupervisedEmOptions,
  maxSteps: number,
): SemiSupervisedEmState[] {
  const { x, labels, classes: K } = problem
  const type = options.covariance ?? 'diag'
  const lambda = options.unlabelledWeight ?? 1
  const reg = options.regularisation ?? 0
  const floor = options.varianceFloor ?? 0
  const tol = options.tolerance ?? 1e-7
  const n = x.length
  const view = matrixView(x as number[][], 'semiSupervisedEm')
  for (let k = 0; k < K; k++)
    if (!labels.includes(k)) throw new Error(`semiSupervisedEm: class ${k} has no labelled row`)
  const oneHot = (c: number) => Array.from({ length: K }, (_, k) => (k === c ? 1 : 0))

  /** An M-step with row weights w: the engine's step, priors over the total weight, variances floored. */
  const maximise = (resp: readonly (readonly number[])[], w: readonly number[]) => {
    const p = gaussianMStep(
      view,
      resp.map((r, i) => r.map((v) => v * w[i])),
      type,
      reg,
    )
    const total = w.reduce((a, v) => a + v, 0)
    return {
      weights: p.weights.map((v) => (v * n) / total),
      means: p.means.map((m) => [...m]),
      covariances: p.covariances.map((c) => c.map((row, a) => row.map((v, b) => (a === b ? Math.max(floor, v) : v)))),
    }
  }

  /** The E-step: responsibilities (clamped on labelled rows) and the per-row objective. */
  const evaluate = (params: ReturnType<typeof maximise>) => {
    const joint = componentLogDensities(x as number[][], params.weights, params.means, params.covariances)
    const { resp, logNorm } = normaliseLogDensities(joint)
    let sumL = 0
    let sumU = 0
    const clamped = resp.map((r, i) => {
      const c = labels[i]
      if (c >= 0) {
        sumL += joint[i][c]
        return oneHot(c)
      }
      sumU += logNorm[i]
      return r
    })
    return { resp: clamped, objective: (sumL + lambda * sumU) / n }
  }

  const w = labels.map((c) => (c >= 0 ? 1 : lambda))
  // State 0: an M-step on the labelled rows alone.
  let params = maximise(
    labels.map((c) => (c >= 0 ? oneHot(c) : oneHot(-1))),
    labels.map((c) => (c >= 0 ? 1 : 0)),
  )
  let e = evaluate(params)
  const states: SemiSupervisedEmState[] = [{ t: 0, ...params, objective: e.objective, converged: lambda === 0 }]
  for (let t = 1; t <= maxSteps && !states[states.length - 1].converged; t++) {
    params = maximise(e.resp, w)
    const previous = e.objective
    e = evaluate(params)
    states.push({ t, ...params, objective: e.objective, converged: Math.abs(e.objective - previous) < tol })
  }
  return states
}

/** A state on the line as the flat two-Gaussian rule of `line-mixtures`: priors, means and variances. */
export function lineRule(s: SemiSupervisedEmState): { weights: number[]; means: number[]; covariances: number[] } {
  return { weights: s.weights, means: s.means.map((m) => m[0]), covariances: s.covariances.map((c) => c[0][0]) }
}
