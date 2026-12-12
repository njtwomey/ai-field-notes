/**
 * The model-merging figure's two-parameter landscape. Each task's loss is a quadratic bowl around its fine-tuned
 * solution, stiff across one direction and flat along another, and the network is symmetric under swapping its two
 * parameters (two hidden units exchanged), so every bowl has a mirror image across θ₁ = θ₂ and a task's loss is the
 * lower of the two: L(θ) = min(q(θ), q(Pθ)) with q(θ) = ½ (θ − c)ᵀ H (θ − c) and P the swap. Composed from omai-engine's
 * `matmul` and `transpose` for the curvatures and the merges of `./model-merging`.
 */
import { matmul, toFlat, transpose } from 'omai-engine/tensor'
import { curvatureWeightedMerge } from './model-merging'

export type Point = readonly [number, number]
/** A symmetric 2 × 2 curvature as [[a, b], [b, c]]. */
export type Curvature = readonly [readonly [number, number], readonly [number, number]]

/** One task: its fine-tuned solution c and the curvature H of its loss there. */
export interface Task {
  readonly centre: Point
  readonly curvature: Curvature
}

/** The swap P(θ₁, θ₂) = (θ₂, θ₁): the same network with its two hidden units exchanged. */
export const swap = (p: Point): Point => [p[1], p[0]]

/** The curvature R diag(stiff, flat) Rᵀ, flat along the unit direction `along` and stiff across it. */
export function curvatureAlong(along: Point, stiff: number, flat: number): Curvature {
  const norm = Math.hypot(along[0], along[1]) || 1
  const ux = along[0] / norm
  const uy = along[1] / norm
  const rotation = [
    [-uy, ux],
    [ux, uy],
  ]
  const h = toFlat(
    matmul(
      matmul(transpose(rotation), [
        [stiff, 0],
        [0, flat],
      ]),
      rotation,
    ),
  )
  const [a = 0, b = 0, , c = 0] = h
  return [
    [a, b],
    [b, c],
  ]
}

/** ½ (θ − c)ᵀ H (θ − c). */
function bowl(p: Point, task: Task): number {
  const dx = p[0] - task.centre[0]
  const dy = p[1] - task.centre[1]
  const [[a, b], [, c]] = task.curvature
  return 0.5 * (a * dx * dx + 2 * b * dx * dy + c * dy * dy)
}

/** A task's loss: the lower of its bowl and the bowl's mirror image. */
export function taskLoss(p: Point, task: Task): number {
  return Math.min(bowl(p, task), bowl(swap(p), task))
}

/** Each task's loss and their sum on a square grid, rows bottom-up (row j at ys[j]), for heatmaps and contours. */
export function lossGrids(
  tasks: readonly Task[],
  axis: readonly number[],
): { perTask: number[][][]; total: number[][] } {
  const perTask = tasks.map((task) => axis.map((y) => axis.map((x) => taskLoss([x, y], task))))
  const total = axis.map((_, j) => axis.map((_, i) => perTask.reduce((s, g) => s + (g[j]?.[i] ?? 0), 0)))
  return { perTask, total }
}

/** The points (1 − s) a + s b, s from 0 to 1 in `n` steps, and each task's loss along them. */
export function lossAlong(
  from: Point,
  direction: Point,
  coefficients: readonly number[],
  tasks: readonly Task[],
): { points: Point[]; perTask: number[][] } {
  const points = coefficients.map((s): Point => [from[0] + s * direction[0], from[1] + s * direction[1]])
  return { points, perTask: tasks.map((task) => points.map((p) => taskLoss(p, task))) }
}

/**
 * The height of the loss barrier along a path: the largest excess of the loss over the straight line between its
 * values at the two ends (0 when the loss along the path is convex).
 */
export function barrier(losses: readonly number[]): number {
  const n = losses.length
  const first = losses[0] ?? 0
  const last = losses[n - 1] ?? 0
  return Math.max(0, ...losses.map((v, k) => v - (first + ((last - first) * k) / Math.max(1, n - 1))))
}

/** The curvature-weighted (Fisher) merge of the tasks' fine-tuned solutions, which minimises the sum of their bowls. */
export function curvatureWeighted(tasks: readonly Task[]): Point {
  const m = curvatureWeightedMerge(
    tasks.map((t) => t.centre),
    tasks.map((t) => t.curvature),
  )
  return [m[0] ?? 0, m[1] ?? 0]
}
