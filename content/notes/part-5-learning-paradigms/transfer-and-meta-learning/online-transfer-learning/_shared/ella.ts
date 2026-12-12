/**
 * Forward transfer through a shared basis: the efficient lifelong learning algorithm (ELLA) of Ruvolo and Eaton on a
 * stream of linear regression tasks, composed from engine calls. It serves the figure of
 * `lifelong-and-continual-transfer` and stands in for a missing engine `ella` (OMAI_ENGINE_GAPS.md,
 * online-transfer-learning-1).
 *
 * The tasks share a true basis L* (d by k, standard normal entries, engine `normal`). Task t has parameters
 * theta_t = L* s_t, with s_t standard normal on a random support of `support` of the k entries. Its inputs are
 * standard normal rows x in R^d and its targets y = theta_t . x + noise * e.
 *
 * ELLA sees the earlier tasks one at a time, with `oldRows` rows each. For task t it fits the single-task optimum
 * theta_t-hat by least squares (engine `linearModel`), keeps D_t = X_t^T X_t / n_t (half the Hessian of the mean squared
 * error), computes the code s_t by the lasso (engine `linearModel` with `l1Ratio: 1`) with L fixed, and updates L in
 * closed form from the accumulated statistics,
 *
 *   [ (1/T) sum_t kron(s_t s_t^T, D_t) + lambda I ] vec(L) = (1/T) sum_t vec(D_t theta_t-hat s_t^T),
 *
 * (engine `kron` and `linalg.solve`, column-major vec). For squared loss the second-order expansion of ELLA is exact, so
 * the code minimises (1/n) |y - X L s|^2 + mu |s|_1, which is how it is computed. Earlier codes are not recomputed.
 *
 * After each earlier task the study scores a fixed set of new tasks with `newRows` rows each: single-task ridge
 * regression with its penalty chosen by leave-one-out (engine `ridgeLoo`, `linearModel`), the ELLA code on the
 * current basis, and the code on the true basis L* (an oracle). With standard normal inputs the excess test error of an
 * estimate is |theta-hat - theta|^2, which is what the study reports, averaged over the new tasks.
 */
import { linearModel, ridgeLoo } from 'omai-engine/linear'
import { linalg } from 'omai-engine/numerics'
import { foldIn, keyFromPath, normal, permutation } from 'omai-engine/random'
import { kron, matmul, tensor, toArray, toFlat, transpose } from 'omai-engine/tensor'

export interface EllaSettings {
  /** Input dimension d. */
  readonly dims: number
  /** Basis size k, of the truth and of ELLA. */
  readonly basis: number
  /** Non-zero entries of each true code. */
  readonly support: number
  /** Rows of each earlier task. */
  readonly oldRows: number
  /** Rows of each new task. */
  readonly newRows: number
  /** Standard deviation of the target noise. */
  readonly noise: number
  /** Lasso weight mu of the codes, and ridge weight lambda of the basis. */
  readonly mu: number
  readonly lambda: number
  /** Earlier tasks in the stream, and new tasks scored after each. */
  readonly tasks: number
  readonly probes: number
  readonly seed: number
}

export const ELLA_DEFAULTS: EllaSettings = {
  dims: 10,
  basis: 4,
  support: 2,
  oldRows: 40,
  newRows: 6,
  noise: 1,
  mu: 0.05,
  lambda: 0.001,
  tasks: 20,
  probes: 40,
  seed: 1,
}

export interface EllaStudy {
  /** Earlier tasks seen, 0 to `tasks`. */
  readonly seen: number[]
  /** Mean excess error on the new tasks after each number of earlier tasks. */
  readonly ella: number[]
  /** Single-task ridge, and the oracle code on the true basis (the same at every stage). */
  readonly single: number
  readonly oracle: number
  /** Mean |theta|^2 of the new tasks: the excess error of predicting zero. */
  readonly zero: number
}

type Matrix = number[][]

/** One task: its parameters and a sample of rows. */
interface Task {
  readonly theta: number[]
  readonly x: Matrix
  readonly y: number[]
}

const dot = (a: readonly number[], b: readonly number[]) => a.reduce((s, v, i) => s + v * (b[i] ?? 0), 0)
const squaredDistance = (a: readonly number[], b: readonly number[]) =>
  a.reduce((s, v, i) => s + (v - (b[i] ?? 0)) ** 2, 0)
/** L s for a d by k basis stored as rows. */
const combine = (L: Matrix, s: readonly number[]) => L.map((row) => dot(row, s))

/** Draw a task of the stream: a sparse code on the true basis, n rows and noisy targets. */
function drawTask(trueBasis: Matrix, o: EllaSettings, n: number, path: number[]): Task {
  const key = keyFromPath(o.seed, ...path)
  const k = o.basis
  const support = Array.from(toFlat(permutation(foldIn(key, 0), k)), Number).slice(0, o.support)
  const values = Array.from(toFlat(normal(foldIn(key, 1), [k])), Number)
  const code = Array.from({ length: k }, (_, j) => (support.includes(j) ? (values[j] ?? 0) : 0))
  const theta = combine(trueBasis, code)
  const x = toArray(normal(foldIn(key, 2), [n, o.dims])) as Matrix
  const e = Array.from(toFlat(normal(foldIn(key, 3), [n])), Number)
  return { theta, x, y: x.map((r, i) => dot(r, theta) + o.noise * (e[i] ?? 0)) }
}

/** The lasso code of a task on a basis: argmin (1/n) |y - X L s|^2 + mu |s|_1. */
function codeOf(task: Task, L: Matrix, mu: number): number[] {
  const design = toArray(matmul(tensor(task.x), tensor(L))) as Matrix
  const fit = linearModel({ family: 'gaussian', alpha: mu / 2, l1Ratio: 1, fitIntercept: false }).fit({
    x: design,
    y: task.y,
  })
  return [...fit.params.coef]
}

const RIDGE_GRID = [0.001, 0.01, 0.1, 0.3, 1, 3, 10, 30, 100]

/** Single-task ridge regression with its penalty chosen by leave-one-out. */
function ridgeOf(task: Task): number[] {
  const best = ridgeLoo({ x: task.x, y: task.y }, RIDGE_GRID, { fitIntercept: false }).bestLoo
  const fit = linearModel({ family: 'gaussian', alpha: best / task.x.length, l1Ratio: 0, fitIntercept: false })
  return [...fit.fit({ x: task.x, y: task.y }).params.coef]
}

/** ELLA over the stream, scoring the new tasks after every earlier task. */
export function ellaStudy(o: EllaSettings): EllaStudy {
  const d = o.dims
  const k = o.basis
  const trueBasis = toArray(normal(keyFromPath(o.seed, 0), [d, k])) as Matrix
  const probes = Array.from({ length: o.probes }, (_, p) => drawTask(trueBasis, o, o.newRows, [2, p]))
  const mean = (f: (t: Task) => number) => probes.reduce((s, t) => s + f(t), 0) / probes.length
  const single = mean((t) => squaredDistance(ridgeOf(t), t.theta))
  const oracle = mean((t) => squaredDistance(combine(trueBasis, codeOf(t, trueBasis, o.mu)), t.theta))
  const zero = mean((t) => dot(t.theta, t.theta))

  // ELLA starts from a random basis and accumulates A = sum kron(s s^T, D) and b = sum vec(D theta-hat s^T).
  let L = toArray(normal(keyFromPath(o.seed, 1), [d, k])) as Matrix
  const A: Matrix = Array.from({ length: d * k }, () => new Array<number>(d * k).fill(0))
  const b = new Array<number>(d * k).fill(0)
  const score = () => mean((t) => squaredDistance(combine(L, codeOf(t, L, o.mu)), t.theta))
  const ella = [score()]
  for (let t = 1; t <= o.tasks; t++) {
    const task = drawTask(trueBasis, o, o.oldRows, [3, t])
    const n = task.x.length
    const thetaHat = [
      ...linearModel({ family: 'gaussian', alpha: 0, fitIntercept: false }).fit({ x: task.x, y: task.y }).params.coef,
    ]
    const X = tensor(task.x)
    const D = (toArray(matmul(transpose(X), X)) as Matrix).map((r) => r.map((v) => v / n))
    const s = codeOf(task, L, o.mu)
    const block = toArray(kron(tensor(s.map((u) => s.map((v) => u * v))), tensor(D))) as Matrix
    block.forEach((row, i) => row.forEach((v, j) => ((A[i] as number[])[j] = (A[i]?.[j] ?? 0) + v)))
    const Dtheta = D.map((r) => dot(r, thetaHat))
    // vec(D theta-hat s^T), column-major: entry (i, j) of the d by k matrix at index j d + i.
    for (let j = 0; j < k; j++)
      for (let i = 0; i < d; i++) b[j * d + i] = (b[j * d + i] ?? 0) + (Dtheta[i] ?? 0) * (s[j] ?? 0)
    const system = A.map((row, i) => row.map((v, j) => v / t + (i === j ? o.lambda : 0)))
    const vecL = Array.from(
      toFlat(
        linalg.solve(
          system,
          b.map((v) => v / t),
        ),
      ),
      Number,
    )
    L = Array.from({ length: d }, (_, i) => Array.from({ length: k }, (_, j) => vecL[j * d + i] ?? 0))
    ella.push(score())
  }
  return { seen: ella.map((_, i) => i), ella, single, oracle, zero }
}
