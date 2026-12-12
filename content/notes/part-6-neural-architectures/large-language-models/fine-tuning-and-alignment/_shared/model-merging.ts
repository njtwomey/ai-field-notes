/**
 * Merging fine-tuned models by arithmetic on their weights, on flat parameter vectors: task vectors, uniform averaging
 * (a model soup), task arithmetic, TIES (trim, elect sign, disjoint mean), spherical linear interpolation as mergekit
 * applies it, and curvature-weighted (Fisher) averaging.
 *
 * Stands in for a missing omai-engine function, `mergeTaskVectors` (OMAI_ENGINE_GAPS.md, section
 * fine-tuning-and-alignment-2). The linear system of curvature-weighted averaging is solved by omai-engine's `solve`.
 */
import { solve } from 'omai-engine/numerics/linalg'
import { toFlat } from 'omai-engine/tensor'

/** A flat parameter vector. */
export type Params = readonly number[]

/** The task vector τ = θ_tuned − θ_base. */
export function taskVector(base: Params, tuned: Params): number[] {
  return tuned.map((v, i) => v - (base[i] ?? 0))
}

/** The uniform average of several parameter vectors of one shape (a uniform model soup). */
export function averageMerge(models: readonly Params[]): number[] {
  const n = models.length
  const d = models[0]?.length ?? 0
  return Array.from({ length: d }, (_, i) => models.reduce((s, m) => s + (m[i] ?? 0), 0) / n)
}

/** Task arithmetic: θ_base + λ Σ_t τ_t. With two models, λ = ½ gives their average. */
export function taskArithmetic(base: Params, tuned: readonly Params[], lambda: number): number[] {
  const taus = tuned.map((m) => taskVector(base, m))
  return base.map((b, i) => b + lambda * taus.reduce((s, tau) => s + (tau[i] ?? 0), 0))
}

/** Every intermediate of a TIES merge, for showing the steps. */
export interface TiesTrace {
  /** The task vectors τ_t. */
  readonly taskVectors: number[][]
  /** τ̂_t: each task vector with all but its `kept` largest-magnitude entries set to 0. */
  readonly trimmed: number[][]
  /** The elected sign of each parameter, sgn(Σ_t τ̂_t): +1, −1, or 0 when nothing survives the trim. */
  readonly elected: number[]
  /** For each parameter, how many trimmed task vectors agree with the elected sign. */
  readonly agreeing: number[]
  /** Parameters where the trimmed task vectors carry both signs. */
  readonly conflicts: number
  /** The merged task vector: the mean of the entries that agree with the elected sign. */
  readonly merged: number[]
  /** The merged model θ_base + λ τ_merged. */
  readonly model: number[]
}

/**
 * TIES merging (Yadav et al., 2023): trim each task vector to its `kept` largest-magnitude entries (ties broken by
 * index), elect each parameter's sign as the sign of the sum of the trimmed entries, average only the entries with
 * that sign, and add the result, scaled by λ, to the base.
 */
export function tiesMerge(
  base: Params,
  tuned: readonly Params[],
  options: { kept: number; lambda: number },
): TiesTrace {
  const d = base.length
  const kept = Math.max(0, Math.min(d, Math.round(options.kept)))
  const taskVectors = tuned.map((m) => taskVector(base, m))
  const trimmed = taskVectors.map((tau) => {
    const order = tau.map((v, i) => ({ v: Math.abs(v), i })).sort((a, b) => b.v - a.v || a.i - b.i)
    const keep = new Set(order.slice(0, kept).map((o) => o.i))
    return tau.map((v, i) => (keep.has(i) ? v : 0))
  })
  const elected = Array.from({ length: d }, (_, i) => Math.sign(trimmed.reduce((s, tau) => s + (tau[i] ?? 0), 0)))
  const agreeing: number[] = []
  const merged: number[] = []
  let conflicts = 0
  for (let i = 0; i < d; i++) {
    const values = trimmed.map((tau) => tau[i] ?? 0).filter((v) => v !== 0)
    if (values.some((v) => v > 0) && values.some((v) => v < 0)) conflicts++
    const agree = values.filter((v) => Math.sign(v) === elected[i])
    agreeing.push(agree.length)
    merged.push(agree.length ? agree.reduce((s, v) => s + v, 0) / agree.length : 0)
  }
  return {
    taskVectors,
    trimmed,
    elected,
    agreeing,
    conflicts,
    merged,
    model: base.map((b, i) => b + options.lambda * (merged[i] ?? 0)),
  }
}

/**
 * Spherical linear interpolation of two vectors, the formula mergekit applies to each output row of two weight tensors: the weights sin((1 − t)Ω)/sin Ω and
 * sin(tΩ)/sin Ω, with Ω the angle between the two vectors, multiply the vectors themselves. Nearly parallel vectors
 * (|cos Ω| above `threshold`) fall back to linear interpolation.
 */
export function slerp(t: number, v0: Params, v1: Params, threshold = 0.9995): number[] {
  const dot = v0.reduce((s, v, i) => s + v * (v1[i] ?? 0), 0)
  const n0 = Math.hypot(...v0)
  const n1 = Math.hypot(...v1)
  const cos = n0 > 0 && n1 > 0 ? dot / (n0 * n1) : 1
  if (Math.abs(cos) > threshold) return v0.map((v, i) => (1 - t) * v + t * (v1[i] ?? 0))
  const omega = Math.acos(Math.max(-1, Math.min(1, cos)))
  const a = Math.sin((1 - t) * omega) / Math.sin(omega)
  const b = Math.sin(t * omega) / Math.sin(omega)
  return v0.map((v, i) => a * v + b * (v1[i] ?? 0))
}

/**
 * Curvature-weighted averaging: θ = (Σ_t H_t)⁻¹ Σ_t H_t θ_t, the minimiser of Σ_t ½ (θ − θ_t)ᵀ H_t (θ − θ_t). With
 * each H_t a diagonal Fisher information this is Fisher merging (Matena and Raffel, 2022); with equal H_t it is the
 * uniform average.
 */
export function curvatureWeightedMerge(
  models: readonly Params[],
  curvatures: readonly (readonly Params[])[],
): number[] {
  const d = models[0]?.length ?? 0
  const total = Array.from({ length: d }, (_, i) =>
    Array.from({ length: d }, (_, j) => curvatures.reduce((s, h) => s + (h[i]?.[j] ?? 0), 0)),
  )
  const rhs = Array.from({ length: d }, (_, i) =>
    models.reduce((s, m, t) => s + (curvatures[t]?.[i] ?? []).reduce((r, h, j) => r + h * (m[j] ?? 0), 0), 0),
  )
  return toFlat(solve(total, rhs))
}
