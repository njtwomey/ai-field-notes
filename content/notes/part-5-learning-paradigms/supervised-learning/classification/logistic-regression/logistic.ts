/**
 * The penalised cross-entropy of two-feature logistic regression with the bias fixed at 0, and the three solvers of
 * the solver race, on the engine: the loss is `binaryCrossEntropyWithLogits` written with tensor primitives, its
 * gradient and Hessian come from autodiff, and the solvers are `gradientDescentAlgorithm`, `newtonAlgorithm` and the
 * `sgd` gradient transformation.
 */
import { grad, hessian } from 'omai-engine/autodiff'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { accuracyScore } from 'omai-engine/metrics'
import { cond, svd } from 'omai-engine/numerics/linalg'
import {
  applyUpdates,
  backtracking,
  gradientDescentAlgorithm,
  type LineSearch,
  newtonAlgorithm,
  sgd as sgdOptimiser,
} from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, item, matmul, mul, sum, take, type Tensor, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { type Algorithm, iterate } from 'omai-engine/trace'
import type { Points } from './datasets'

export type Vec = [number, number]

/** A dataset as tensors (X is n × 2, y holds n labels in {0, 1}) with the L2 penalty λ. */
export type Problem = { X: Tensor; y: Tensor; n: number; lambda: number }

export function problemOf(data: Points, lambda: number): Problem {
  return { X: tensor(data.x.map((v, i) => [v, data.y[i]])), y: tensor(data.group), n: data.group.length, lambda }
}

/** Mean cross-entropy of the rows `X`, `y` at w, plus (λ/2)‖w‖². Written with primitives, so autodiff applies. */
function lossOn(X: Value, y: Value, lambda: number, w: Value): Value {
  const data = binaryCrossEntropyWithLogits(matmul(X, w), y)
  return lambda === 0 ? data : add(data, mul(0.5 * lambda, sum(mul(w, w))))
}

/** The penalised loss of the whole dataset at w. */
export const loss = (p: Problem, w: Vec): number => item(lossOn(p.X, p.y, p.lambda, tensor(w)))

/** The loss as a function of w, the objective the solvers minimise. */
const objective =
  (p: Problem) =>
  (w: Value): Value =>
    lossOn(p.X, p.y, p.lambda, w)

/** ∇L(w), from autodiff. */
export const gradient = (p: Problem, w: Vec): Vec => {
  const [a, b] = toFlat(grad(objective(p))(tensor(w)))
  return [a, b]
}

/** ∇²L(w) as rows, from autodiff. */
export const hessianAt = (p: Problem, w: Vec): number[][] => toArray(hessian(objective(p))(w)) as number[][]

/** The share of examples on the correct side of the boundary w·x = 0 (predicted class 1 when the logit is ≥ 0). */
export const accuracyAt = (p: Problem, w: Vec): number =>
  accuracyScore(
    toFlat(p.y),
    toFlat(matmul(p.X, tensor(w))).map((z) => (z >= 0 ? 1 : 0)),
  ).estimate.value

/** Condition number of the Hessian at w. */
export const hessianCondition = (p: Problem, w: Vec): number => item(cond(hessianAt(p, w)))

/** The smoothness constant L = λmax(XᵀX)/(4n) + λ, a bound on the curvature since p(1 − p) ≤ 1/4. */
export const smoothness = (p: Problem): number => toFlat(svd(p.X).s)[0] ** 2 / (4 * p.n) + p.lambda

/** Iterates beyond this norm count as diverged, so a runaway path does not stretch the plots. */
const LIMIT = 1e3
const finite = ([a, b]: Vec) => Number.isFinite(a) && Number.isFinite(b) && Math.hypot(a, b) < LIMIT

/** The part of a solver's state the paths read: the iterate and why the solver stopped, if it did. */
type SolverState = { readonly x: Float64Array; readonly stop?: { readonly status: string; readonly message: string } }

/** omai's Newton stops ('failed') after an accepted step that raises both the loss and the gradient norm. */
const noDecrease = (stop: SolverState['stop']) => stop?.status === 'failed' && stop.message.startsWith('no decrease')

/**
 * The iterates of `steps` steps of the solver `make` builds from a start, up to the first that diverged, padded with
 * the last to `steps` + 1 points when the run stopped early because it converged or stalled. With `memoryless` (a
 * method whose next step depends on the iterate only, such as undamped Newton) a run that stopped after a step that
 * made the loss worse is continued from where it stopped, so a diverging or oscillating path is followed to the end.
 */
function iterates<S extends SolverState>(
  make: (from: Vec) => Algorithm<S>,
  start: Vec,
  steps: number,
  memoryless = false,
): Vec[] {
  const path: Vec[] = [start]
  for (;;) {
    let last: S | undefined
    let first = true
    for (const { state } of iterate(make(path[path.length - 1]), { maxSteps: steps + 1 - path.length })) {
      if (first) {
        first = false
        continue
      }
      const w: Vec = [state.x[0], state.x[1]]
      if (!finite(w)) return path
      path.push(w)
      last = state
    }
    const stop = last?.stop
    if (path.length >= steps + 1 || !stop) break
    if (memoryless && noDecrease(stop)) continue
    // A non-finite value, or a Newton direction that could not be solved for, ends the path as divergence does.
    if (
      stop.status === 'diverged' ||
      (stop.status === 'failed' && !noDecrease(stop) && !stop.message.startsWith('line search'))
    )
      return path
    break
  }
  while (path.length < steps + 1) path.push(path[path.length - 1])
  return path
}

/** `steps` steps of gradient descent, w ← w − η∇L(w), from `start`. The gradient-norm test is off. */
export function descend(p: Problem, start: Vec, eta: number, steps: number): Vec[] {
  const f = objective(p)
  return iterates(
    (from) => gradientDescentAlgorithm(f, from, { step: 'fixed', learningRate: eta, gradTol: 0 }),
    start,
    steps,
  )
}

/** The full step α = 1 of undamped Newton: a line search that accepts the first trial. */
const fullStep: LineSearch = (phi) => {
  const at = phi.at(1)
  return {
    alpha: 1,
    value: at.value,
    slope: at.slope,
    ...(at.grad ? { grad: at.grad } : {}),
    success: true,
    evaluations: 1,
    gradEvaluations: 1,
    trials: [{ alpha: 1, value: at.value, slope: at.slope }],
    message: 'full step',
  }
}

/** `steps` Newton steps −H⁻¹∇L; with `damped`, each is halved until the loss decreases enough (Armijo). */
export function newtonPath(p: Problem, start: Vec, damped: boolean, steps: number): Vec[] {
  const f = objective(p)
  const lineSearch = damped ? backtracking({ interpolation: 'halving', rho: 0.5, c1: 1e-4 }) : fullStep
  return iterates((from) => newtonAlgorithm(f, from, { lineSearch, gradTol: 0 }), start, steps, !damped)
}

/**
 * Mini-batch SGD for `passes` passes over the data, each in a fresh random order from the generator seeded by
 * `seed`, with batches of `batch` examples and step η, or η/(1 + pass) with `decay`. Returns every step and the index
 * in `steps` where each pass ends.
 */
export function sgd(p: Problem, start: Vec, eta: number, batch: number, decay: boolean, seed: number, passes: number) {
  const random = new Generator(keyFromPath(0, seed))
  const perPass = Math.ceil(p.n / batch)
  const rule = sgdOptimiser({ learningRate: (t) => (decay ? eta / (1 + Math.floor(t / perPass)) : eta) })
  let w: Value = tensor(start)
  let state = rule.init(w)
  const steps: Vec[] = [start]
  const ends = [0]
  for (let pass = 0; pass < passes; pass++) {
    const order = toFlat(random.permutation(p.n))
    for (let s = 0; s < p.n; s += batch) {
      const rows = order.slice(s, s + batch)
      const Xb = take(p.X, rows)
      const yb = take(p.y, rows)
      const g = grad((v: Value) => lossOn(Xb, yb, p.lambda, v))(w)
      const out = rule.update(g, state, w)
      state = out.state
      w = applyUpdates(w, out.updates) as Value
      const next = toFlat(w) as Vec
      if (!finite(next)) return { steps, ends }
      steps.push(next)
    }
    ends.push(steps.length - 1)
  }
  return { steps, ends }
}
