/**
 * Soft parameter sharing on a family of one-feature regression tasks, for the figure of `multi-task-learning`
 * (SoftSharing). Composed from engine calls: the shared-plus-task-specific model is one engine `ridgeSolve` on an
 * augmented design, and the empirical-Bayes choice of the sharing strength is the engine `mixedModel` (random slopes,
 * fitted by restricted maximum likelihood).
 *
 * Task t has slope w_t ~ N(SLOPE_MEAN, SLOPE_SD²), inputs x ~ N(0, 1) and targets y = w_t x + ε, ε ~ N(0, NOISE²).
 */
import { ridgeSolve } from 'omai-engine/kernel-methods'
import { mixedModel } from 'omai-engine/linear'
import { foldIn, Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export const TASKS = 8
export const SLOPE_MEAN = 1
export const SLOPE_SD = 0.5
export const NOISE = 1
/** Penalty λ₂ on the shared weight; small, so the shared weight is close to unpenalised. */
export const SHARED_PENALTY = 0.01

/** One draw of the task family: inputs, targets and true slopes. */
export interface SharingData {
  readonly x: number[][]
  readonly y: number[][]
  readonly w: number[]
}

/** Draw TASKS tasks with `n` examples each. */
export function sharingTasks(seed: number, n: number): SharingData {
  const g = new Generator(keyFromPath(seed, 21))
  const w = toFlat(g.normal([TASKS])).map((z) => SLOPE_MEAN + SLOPE_SD * z)
  const x: number[][] = []
  const y: number[][] = []
  w.forEach((wt, t) => {
    const r = new Generator(foldIn(keyFromPath(seed, 22), t))
    const xs = toFlat(r.normal([n]))
    const e = toFlat(r.normal([n]))
    x.push(xs)
    y.push(xs.map((v, i) => wt * v + NOISE * (e[i] ?? 0)))
  })
  return { x, y, w }
}

/**
 * Task slopes w_t = w₀ + v_t minimising Σ_t ‖y_t − x_t w_t‖² + λ₁ Σ_t v_t² + λ₂ w₀². With u₀ = √λ₂ w₀ and
 * u_t = √λ₁ v_t the penalty is ‖u‖², so this is ridge regression with penalty 1 on the features x/√λ₂ (shared column)
 * and x/√λ₁ (the task's own column).
 */
export function softSharingSlopes(d: SharingData, lambda1: number, lambda2 = SHARED_PENALTY): number[] {
  const rows: number[][] = []
  const targets: number[] = []
  d.x.forEach((xs, t) =>
    xs.forEach((v, i) => {
      const row = new Array<number>(1 + TASKS).fill(0)
      row[0] = v / Math.sqrt(lambda2)
      row[1 + t] = v / Math.sqrt(lambda1)
      rows.push(row)
      targets.push(d.y[t]?.[i] ?? 0)
    }),
  )
  const u = ridgeSolve(rows, targets, 1).weights
  const w0 = (u[0] ?? 0) / Math.sqrt(lambda2)
  return d.x.map((_, t) => w0 + (u[1 + t] ?? 0) / Math.sqrt(lambda1))
}

/** Each task fitted alone by least squares through the origin. */
export function independentSlopes(d: SharingData): number[] {
  return d.x.map((xs, t) => {
    const sxy = xs.reduce((s, v, i) => s + v * (d.y[t]?.[i] ?? 0), 0)
    const sxx = xs.reduce((s, v) => s + v * v, 0)
    return sxy / sxx
  })
}

/**
 * The empirical-Bayes sharing strength: a mixed model with a fixed slope and a random slope per task, fitted by REML,
 * gives σ̂² and the slope variance ψ̂; soft sharing with λ₁ = σ̂² / ψ̂ is its best linear unbiased prediction.
 */
export function remlSharing(d: SharingData): { lambda: number; sigma2: number; psi: number; slopes: number[] } {
  const x: number[][] = []
  const y: number[] = []
  d.x.forEach((xs, t) =>
    xs.forEach((v, i) => {
      x.push([t, v])
      y.push(d.y[t]?.[i] ?? 0)
    }),
  )
  const fit = mixedModel({ fitIntercept: false, randomIntercept: false, randomSlopes: [0] }).fit({ x, y })
  const { sigma2, randomCovariance, coef, randomEffects } = fit.params
  const psi = Math.max(1e-9, randomCovariance[0]?.[0] ?? 0)
  return {
    lambda: sigma2 / psi,
    sigma2,
    psi,
    slopes: randomEffects.map((b) => (coef[0] ?? 0) + (b[0] ?? 0)),
  }
}

/** Mean excess risk over the tasks at x ~ N(0, 1): the average of (ŵ_t − w_t)². */
export function excessRisk(slopes: readonly number[], w: readonly number[]): number {
  return slopes.reduce((s, v, t) => s + (v - (w[t] ?? 0)) ** 2, 0) / slopes.length
}
