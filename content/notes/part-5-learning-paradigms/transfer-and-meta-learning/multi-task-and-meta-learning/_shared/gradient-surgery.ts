/**
 * Gradient-combination rules of multi-task learning for `gradient-conflict-in-multi-task-learning` (GradientSurgery),
 * composed from engine calls. They stand in for missing engine functions (OMAI_ENGINE_GAPS.md,
 * multi-task-and-meta-learning-1):
 *
 * - `pcGrad`: projecting conflicting gradients (Yu et al., 2020). Each task gradient is projected, in a fixed order
 *   over the other tasks, onto the normal plane of every original gradient it conflicts with; the results are summed.
 * - `mgdaDirection`: the multiple-gradient descent direction (Désidéri, 2012; Sener and Koltun, 2018), the
 *   minimum-norm point of the convex hull of the gradients, from the engine's `quadprog` over the simplex.
 *
 * Task gradients of the two-task quadratic come from engine `grad`.
 */
import { grad } from 'omai-engine/autodiff'
import { quadprog } from 'omai-engine/optim'
import { mul, square, sub, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'

export type Vec = number[]

const dot = (a: Vec, b: Vec) => a.reduce((s, v, i) => s + v * (b[i] ?? 0), 0)

/** PCGrad: sum of the task gradients, each projected off every other original gradient it conflicts with. */
export function pcGrad(grads: readonly Vec[]): Vec {
  const out = new Array<number>(grads[0]?.length ?? 0).fill(0)
  grads.forEach((gi, i) => {
    const g = [...gi]
    grads.forEach((gj, j) => {
      if (j === i) return
      const d = dot(g, gj)
      const n = dot(gj, gj)
      if (d < 0 && n > 0) for (let c = 0; c < g.length; c++) g[c] = (g[c] ?? 0) - (d / n) * (gj[c] ?? 0)
    })
    for (let c = 0; c < g.length; c++) out[c] = (out[c] ?? 0) + (g[c] ?? 0)
  })
  return out
}

/**
 * MGDA: weights λ on the simplex minimising ‖Σ λ_t g_t‖² (engine `quadprog` with P the Gram matrix), and the
 * combined direction d = Σ λ_t g_t. Wherever d ≠ 0, −d decreases every task's loss to first order.
 */
export function mgdaDirection(grads: readonly Vec[]): { weights: number[]; direction: Vec } {
  const T = grads.length
  const gram = grads.map((a) => grads.map((b) => dot(a, b)))
  const r = quadprog({
    P: gram,
    q: new Array<number>(T).fill(0),
    A: [new Array<number>(T).fill(1)],
    b: [1],
    lb: new Array<number>(T).fill(0),
    ub: new Array<number>(T).fill(1),
  })
  const weights = Array.from(toFlat(r.x)).map((w) => Math.max(0, w))
  const total = weights.reduce((s, w) => s + w, 0) || 1
  const lambda = weights.map((w) => w / total)
  const direction = new Array<number>(grads[0]?.length ?? 0).fill(0)
  grads.forEach((g, t) => g.forEach((v, c) => (direction[c] = (direction[c] ?? 0) + (lambda[t] ?? 0) * v)))
  return { weights: lambda, direction }
}

export type Rule = 'sum' | 'pcgrad' | 'mgda'

/** Two quadratic tasks: L_1 = ½ s ‖θ − c_1‖², L_2 = ½ ‖θ − c_2‖². */
export interface TwoTasks {
  readonly c1: readonly [number, number]
  readonly c2: readonly [number, number]
  /** The scale s of task 1's loss. */
  readonly scale: number
}

const loss = (c: readonly [number, number], s: number) => (theta: Value) =>
  mul(0.5 * s, sum(square(sub(theta, tensor([...c])))))

/** The two task gradients at θ, from engine `grad`. */
export function taskGradients(tasks: TwoTasks, theta: readonly [number, number]): [Vec, Vec] {
  const th = tensor([...theta])
  return [Array.from(toFlat(grad(loss(tasks.c1, tasks.scale))(th))), Array.from(toFlat(grad(loss(tasks.c2, 1))(th)))]
}

/** The task losses at θ. */
export function taskLosses(tasks: TwoTasks, theta: readonly [number, number]): [number, number] {
  const d1 = (theta[0] - tasks.c1[0]) ** 2 + (theta[1] - tasks.c1[1]) ** 2
  const d2 = (theta[0] - tasks.c2[0]) ** 2 + (theta[1] - tasks.c2[1]) ** 2
  return [0.5 * tasks.scale * d1, 0.5 * d2]
}

/** The update direction of a rule. MGDA's convex combination is doubled so that equal weights give the sum. */
export function combine(rule: Rule, grads: readonly Vec[]): Vec {
  if (rule === 'pcgrad') return pcGrad(grads)
  if (rule === 'mgda') return mgdaDirection(grads).direction.map((v) => grads.length * v)
  return grads.reduce((s, g) => s.map((v, i) => v + (g[i] ?? 0)), new Array<number>(grads[0]?.length ?? 0).fill(0))
}

/** Gradient descent from θ₀ with step η along a rule's direction; the path, one point per step. */
export function descend(
  rule: Rule,
  tasks: TwoTasks,
  start: readonly [number, number],
  rate: number,
  steps: number,
): [number, number][] {
  const path: [number, number][] = [[start[0], start[1]]]
  let th: [number, number] = [start[0], start[1]]
  for (let s = 0; s < steps; s++) {
    const d = combine(rule, taskGradients(tasks, th))
    th = [th[0] - rate * (d[0] ?? 0), th[1] - rate * (d[1] ?? 0)]
    path.push(th)
  }
  return path
}
