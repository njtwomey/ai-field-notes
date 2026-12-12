/**
 * The learning-curve experiment of the threshold figure, run in the site's stage worker: mean risk and standard error
 * of the supervised and the low-density threshold per labelled size, over repeated seeded draws.
 */
import { keyFromPath } from 'omai-engine/random'
import { clustersProblem, thresholdLearningCurve, uniformProblem } from '../_shared/threshold-problems'

/** The problem as plain data. */
export type ProblemSpec = { kind: 'clusters'; separation: number } | { kind: 'uniform'; boundary: number }

export type CurveInput = {
  spec: ProblemSpec
  perClass: number[]
  unlabelled: number
  repeats: number
  seed: number
}

export type Curves = {
  input: CurveInput
  supervised: { mean: number; se: number }[]
  semiSupervised: { mean: number; se: number }[]
}

export function learningCurve(input: CurveInput): Curves {
  const problem =
    input.spec.kind === 'clusters' ? clustersProblem(input.spec.separation) : uniformProblem(input.spec.boundary)
  const c = thresholdLearningCurve(keyFromPath(0, 'threshold-curves', input.seed), problem, {
    perClass: input.perClass,
    unlabelled: input.unlabelled,
    repeats: input.repeats,
  })
  return { input, ...c }
}
