/**
 * Gradient-combination rules of multi-task learning on a two-task quadratic, for `gradient-conflict-in-multi-task-learning`
 * (GradientSurgery). The rules are the engine's: `pcGrad` projects each task gradient off the others it conflicts with
 * (Yu et al., 2020), and `mgdaDirection` is the minimum-norm point of the convex hull of the gradients (Désidéri, 2012;
 * Sener and Koltun, 2018). Task gradients come from engine `grad`.
 */
import { grad } from 'omai-engine/autodiff'
import { mgdaDirection as engineMgda, pcGrad } from 'omai-engine/optim'
import { mul, square, sub, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'

export type Vec = number[]

/** MGDA's weights λ on the simplex and the direction d = Σ λ_t g_t, as plain arrays (engine `mgdaDirection`). */
export function mgdaDirection(grads: readonly Vec[]): { weights: number[]; direction: Vec } {
  const r = engineMgda(grads)
  return { weights: Array.from(toFlat(r.weights)), direction: Array.from(toFlat(r.direction as Value)) }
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
  if (rule === 'pcgrad') return Array.from(toFlat(pcGrad(grads) as Value))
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
