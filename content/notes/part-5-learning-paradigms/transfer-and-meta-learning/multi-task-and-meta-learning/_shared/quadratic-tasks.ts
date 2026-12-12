/**
 * Quadratic tasks for the meta-gradient figures of `model-agnostic-meta-learning` and `reptile`, composed from engine
 * calls. Task i has loss L_i(θ) = ½ a_i ‖θ − c_i‖² in two dimensions: optimum c_i, isotropic curvature a_i. Support and
 * query losses coincide, so adaptation is k steps of gradient descent of size α on L_i itself.
 *
 * With B_i = 1 − α a_i, k steps leave the error φ_i − c_i = B_i^k (θ − c_i), and each method's meta-update is a weighted
 * sum of the errors θ − c_i, so its fixed point is the weighted mean of the task optima Σ w_i c_i / Σ w_i with
 *   pooled training w_i = a_i,  MAML w_i = a_i B_i^{2k},  first-order MAML w_i = a_i B_i^k,  Reptile w_i = 1 − B_i^k.
 * The figures compute the meta-gradients with nested engine `grad` and check them against these weights.
 */
import { grad } from 'omai-engine/autodiff'
import { add, mul, square, sub, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'

export interface QuadTask {
  /** The task's optimum c_i. */
  readonly c: readonly [number, number]
  /** The task's curvature a_i > 0. */
  readonly a: number
}

export type QuadMethod = 'pooled' | 'maml' | 'fomaml' | 'reptile'

/** L_i(θ) = ½ a_i ‖θ − c_i‖². */
export const taskLoss = (t: QuadTask, theta: Value): Value => mul(0.5 * t.a, sum(square(sub(theta, tensor([...t.c])))))

/** k gradient steps of size α on L_i from θ (engine `grad`, so the steps are differentiable). */
export function adaptQuad(t: QuadTask, theta: Value, alpha: number, k: number): Value {
  let phi = theta
  for (let s = 0; s < k; s++) phi = sub(phi, mul(alpha, grad((p: Value) => taskLoss(t, p))(phi)))
  return phi
}

/** The summed loss after adaptation, Σ_i L_i(φ_i(θ)). */
export const mamlObjective = (tasks: readonly QuadTask[], theta: Value, alpha: number, k: number): Value =>
  tasks.map((t) => taskLoss(t, adaptQuad(t, theta, alpha, k))).reduce((s, v) => add(s, v))

/** The summed loss before adaptation, Σ_i L_i(θ). */
export const pooledObjective = (tasks: readonly QuadTask[], theta: Value): Value =>
  tasks.map((t) => taskLoss(t, theta)).reduce((s, v) => add(s, v))

const vec = (v: Value): [number, number] => {
  const f = toFlat(v)
  return [f[0] ?? 0, f[1] ?? 0]
}

/**
 * The meta-gradient of each method at θ, from engine `grad`: pooled ∇ Σ L_i(θ); MAML ∇_θ Σ L_i(φ_i(θ)) through the
 * steps; first-order MAML Σ ∇L_i(φ_i); Reptile Σ (θ − φ_i) / α, scaled to be comparable with a gradient.
 */
export function metaGradients(
  tasks: readonly QuadTask[],
  theta: readonly [number, number],
  alpha: number,
  k: number,
): Record<QuadMethod, [number, number]> {
  const th = tensor([...theta])
  const pooled = vec(grad((p: Value) => pooledObjective(tasks, p))(th))
  const maml = vec(grad((p: Value) => mamlObjective(tasks, p, alpha, k))(th))
  let fo: [number, number] = [0, 0]
  let rep: [number, number] = [0, 0]
  for (const t of tasks) {
    const phi = adaptQuad(t, th, alpha, k)
    const g = vec(grad((p: Value) => taskLoss(t, p))(phi))
    const d = vec(sub(th, phi))
    fo = [fo[0] + g[0], fo[1] + g[1]]
    rep = [rep[0] + d[0] / alpha, rep[1] + d[1] / alpha]
  }
  return { pooled, maml, fomaml: fo, reptile: rep }
}

/** The weight w_i of a task in a method's fixed point (see the module comment). */
export function taskWeight(method: QuadMethod, t: QuadTask, alpha: number, k: number): number {
  const b = (1 - alpha * t.a) ** k
  if (method === 'pooled') return t.a
  if (method === 'maml') return t.a * b * b
  if (method === 'fomaml') return t.a * b
  return 1 - b
}

/** A method's fixed point, the weighted mean of the task optima. */
export function fixedPoint(method: QuadMethod, tasks: readonly QuadTask[], alpha: number, k: number): [number, number] {
  const w = tasks.map((t) => taskWeight(method, t, alpha, k))
  const total = w.reduce((s, v) => s + v, 0)
  return [0, 1].map((j) => tasks.reduce((s, t, i) => s + (w[i] ?? 0) * (t.c[j] ?? 0), 0) / total) as [number, number]
}

/** Σ_i L_i after k steps from θ, in closed form (for grids): Σ ½ a_i B_i^{2k} ‖θ − c_i‖². */
export function adaptedLossAt(tasks: readonly QuadTask[], theta: readonly [number, number], alpha: number, k: number) {
  return tasks.reduce((s, t) => {
    const b = (1 - alpha * t.a) ** k
    return s + 0.5 * t.a * b * b * ((theta[0] - t.c[0]) ** 2 + (theta[1] - t.c[1]) ** 2)
  }, 0)
}
