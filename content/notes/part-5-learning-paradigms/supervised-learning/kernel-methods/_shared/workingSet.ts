/**
 * The working-set study of the solving-support-vector-machines note, composed from engine calls: two moons from the
 * engine's `moons` generator, the RBF Gram matrix (`gram`), and the engine's SMO (`smoAlgorithm`) run step by step
 * with the maximal-violating-pair rule and with Fan, Chen and Lin's second-order rule, recording the KKT violation
 * and the dual objective after every pair update.
 */
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { gram, rbfKernel } from 'omai-engine/kernels'
import { smoAlgorithm } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export type Rule = 'first-order' | 'second-order'
export const RULES: Rule[] = ['first-order', 'second-order']
export const RULE_LABELS: Record<Rule, string> = {
  'first-order': 'maximal violating pair',
  'second-order': 'second-order selection',
}
/** The stopping tolerance on the KKT violation (LIBSVM's default). */
export const TOL = 1e-3
const MAX_STEPS = 20000

/** The settings of one race. */
export interface RaceSetting {
  readonly n: number
  readonly noise: number
  readonly seed: number
  readonly C: number
  readonly lengthScale: number
}

/** One rule's run: the KKT violation and the dual objective after each step. */
export interface Trace {
  readonly violation: number[]
  readonly dual: number[]
  readonly steps: number
  readonly support: number
}

/** The SVM dual of a moons sample: Q_ij = y_i y_j k(x_i, x_j) with labels ±1. */
function dualProblem(s: RaceSetting) {
  const { data } = generate(moons, { knobs: { n: s.n, noise: s.noise }, key: keyFromPath(0, s.seed) })
  const x = toArray(data.x) as number[][]
  const y = toFlat(data.y).map((v) => (v === 1 ? 1 : -1))
  const K = toArray(gram(rbfKernel({ lengthScale: s.lengthScale }), x)) as number[][]
  const Q = K.map((r, i) => r.map((v, j) => v * y[i] * y[j]))
  return { Q, y, p: Array<number>(y.length).fill(-1), C: s.C }
}

/** Runs SMO with one selection rule to the tolerance, recording each step. */
function run(problem: ReturnType<typeof dualProblem>, rule: Rule, tol: number): Trace {
  const states = Array.from(
    iterate(smoAlgorithm(problem, { selection: rule, shrinking: false, tol }), {
      maxSteps: MAX_STEPS,
    }),
    (e) => e.state,
  )
  // A state's violation is measured at the selection that follows it, so the violation at α_t is read from state t + 1.
  const violation: number[] = []
  const dual: number[] = []
  for (let t = 1; t < states.length; t++) {
    const s = states[t]
    if (s.pair === undefined) break
    const next = states[t + 1]
    violation.push(next ? next.violation : s.violation)
    let d = 0
    for (let i = 0; i < s.alpha.length; i++) d += s.alpha[i] - 0.5 * s.alpha[i] * (s.grad[i] + 1)
    dual.push(d)
  }
  const last = states[states.length - 1]
  return {
    violation,
    dual,
    steps: violation.length,
    support: Array.from(last.alpha).filter((a) => a > 1e-9).length,
  }
}

/**
 * Both rules on the same dual, and the optimal dual value from a second-order run to a tolerance of 10⁻⁹.
 *
 * @param s - The data and SVM settings.
 * @returns Each rule's trace and the optimal dual objective.
 */
export function workingSetRace(s: RaceSetting) {
  const problem = dualProblem(s)
  const traces = Object.fromEntries(RULES.map((r) => [r, run(problem, r, TOL)])) as Record<Rule, Trace>
  const reference = run(problem, 'second-order', 1e-9)
  const optimum = Math.max(
    reference.dual[reference.dual.length - 1] ?? 0,
    ...RULES.map((r) => Math.max(...traces[r].dual)),
  )
  return { traces, optimum }
}
