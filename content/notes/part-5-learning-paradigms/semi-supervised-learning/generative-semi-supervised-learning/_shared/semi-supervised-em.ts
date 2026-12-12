/**
 * Semi-supervised EM for Gaussian classes with one shared covariance (Nigam et al. 2000; Cozman, Cohen and Cirelo
 * 2003), composed from the engine's Gaussian-mixture pieces: the responsibilities of a labelled point are clamped to
 * its class, those of an unlabelled point are its posterior, and every unlabelled point counts with weight λ in the
 * M-step, so (Σ_L log π_y N(x | μ_y, Σ) + λ Σ_U log Σ_k π_k N(x | μ_k, Σ)) / (n_L + λ n_U) never decreases.
 * State 0 is the labelled-only fit: the labelled class frequencies and means and the pooled within-class covariance
 * plus a ridge.
 */
import { matrixView } from 'omai-engine/learn'
import {
  componentLogDensities,
  gaussianMStep,
  type MixtureParameters,
  normaliseLogDensities,
} from 'omai-engine/mixture'

/** The data of a fit: rows, a class per labelled row (−1 unlabelled) and the number of classes. */
export interface EmProblem {
  readonly x: number[][]
  readonly labels: readonly number[]
  readonly classes: number
}

/** One EM state: the parameters, the responsibilities at them and the objective per unit of weight. */
export interface EmState extends MixtureParameters {
  readonly t: number
  readonly responsibilities: number[][]
  readonly objective: number
  readonly converged: boolean
}

/** The M-step with row weights: the weighted responsibilities through the engine's tied M-step, weights renormalised. */
function mStep(problem: EmProblem, resp: number[][], rowWeight: readonly number[], reg: number): MixtureParameters {
  const weighted = resp.map((r, i) => r.map((v) => v * rowWeight[i]))
  const p = gaussianMStep(matrixView(problem.x, 'semiSupervisedEm'), weighted, 'tied', reg)
  const total = p.weights.reduce((a, v) => a + v, 0)
  return { ...p, weights: p.weights.map((v) => v / total) }
}

/** The class posterior of rows under a state's parameters, row-major n × K. */
export function classPosterior(params: MixtureParameters, x: number[][]): Float64Array {
  const { resp } = normaliseLogDensities(componentLogDensities(x, params.weights, params.means, params.covariances))
  return Float64Array.from(resp.flat())
}

/**
 * The whole EM trace from the labelled-only fit (state 0) until the objective changes by less than `tolerance` or
 * `maxSteps` steps.
 */
export function semiSupervisedEm(
  problem: EmProblem,
  options: { unlabelledWeight: number; ridge?: number; regularisation?: number; tolerance?: number; maxSteps: number },
): EmState[] {
  const { x, labels, classes: K } = problem
  const lambda = options.unlabelledWeight
  const reg = options.regularisation ?? 1e-6
  const tol = options.tolerance ?? 1e-8
  const n = labels.length
  const nL = labels.filter((c) => c >= 0).length
  const scale = nL + lambda * (n - nL)
  const oneHot = (c: number) => Array.from({ length: K }, (_, k) => (k === c ? 1 : 0))
  const evaluate = (params: MixtureParameters, t: number, previous: number): EmState => {
    const lj = componentLogDensities(x, params.weights, params.means, params.covariances)
    const { resp, logNorm } = normaliseLogDensities(lj)
    let sumL = 0
    let sumU = 0
    const r = labels.map((c, i) => {
      if (c >= 0) {
        sumL += lj[i][c]
        return oneHot(c)
      }
      sumU += logNorm[i]
      return resp[i]
    })
    const objective = (sumL + lambda * sumU) / scale
    return {
      t,
      ...params,
      responsibilities: r,
      objective,
      converged: t > 0 && Math.abs(objective - previous) < tol,
    }
  }
  const labelledOnly = mStep(
    problem,
    labels.map((c) => (c >= 0 ? oneHot(c) : new Array<number>(K).fill(0))),
    labels.map((c) => (c >= 0 ? 1 : 0)),
    options.ridge ?? 0.1,
  )
  const rowWeight = labels.map((c) => (c >= 0 ? 1 : lambda))
  const states = [evaluate(labelledOnly, 0, NaN)]
  while (states.length <= options.maxSteps && !states[states.length - 1].converged) {
    const s = states[states.length - 1]
    states.push(evaluate(mStep(problem, s.responsibilities, rowWeight, reg), s.t + 1, s.objective))
  }
  return states
}
