/**
 * Gradient flow of the deep linear objectives of Littwin et al. (2024) for the joint-embedding predictive architectures
 * figure, integrated with omai-engine `odeint`. Each feature i of the two views has a cross-covariance λ_i (the variance
 * the views share) and a regression coefficient ρ_i = λ_i / σ_i², where σ_i² is the feature's variance in the context
 * view. With a depth-L linear encoder whose gain on the feature is w, a linear decoder or predictor, and a balanced
 * start at w(0) = ε, the per-feature dynamics are (up to a constant factor in time)
 *
 *   MAE (reconstruct the target view):        dw/dt = λ w^(2 - 1/L) - (λ/ρ) w³,  w → ρ^(L/(L+1)),
 *   JEPA (predict the stop-gradient target):  dw/dt = λ w^(3 - 1/L) - (λ/ρ) w³,  w → ρ^L.
 */
import { odeint } from 'omai-engine/dynamics/ode'
import { tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** One feature of the two views: the variance they share and the variance of the context view's own noise. */
export interface ViewFeature {
  readonly name: string
  /** λ: the shared variance, which is the cross-covariance of the two views on this feature. */
  readonly shared: number
  /** ν: the variance of the noise each view adds independently. */
  readonly noise: number
}

/** The regression coefficient ρ = λ / (λ + ν) of the target view's feature on the context view's. */
export const regressionCoefficient = (f: ViewFeature): number => f.shared / (f.shared + f.noise)

/** The input of {@link linearSelfSupervision}. */
export interface LinearJepaInput {
  readonly features: readonly ViewFeature[]
  /** The encoder depth L (an integer of at least 1). */
  readonly depth: number
  /** The initial gain ε of every feature, 0 < ε < 1. */
  readonly init: number
  /** The end of the time axis. */
  readonly horizon: number
  /** The number of log-spaced output times. */
  readonly points?: number
}

/** The encoder gain of every feature over time under both objectives, and the limits they approach. */
export interface LinearJepaResult {
  readonly times: number[]
  /** mae[i][k]: the gain of feature i at times[k] when the decoder reconstructs the target view. */
  readonly mae: number[][]
  /** jepa[i][k]: the gain when the predictor regresses the target encoder's output (stop-gradient). */
  readonly jepa: number[][]
  readonly maeLimit: number[]
  readonly jepaLimit: number[]
  /** The first output time at which each feature's gain reaches twice its starting value ε (NaN if it never does). */
  readonly maeDoublingTime: number[]
  readonly jepaDoublingTime: number[]
}

/** The two per-feature fields side by side: y = [w_mae(0..F-1), w_jepa(0..F-1)]. */
function field(features: readonly ViewFeature[], depth: number) {
  const lambda = features.map((f) => f.shared)
  const rho = features.map(regressionCoefficient)
  const F = features.length
  return (_t: number, y: Value): Value => {
    const w = toFlat(y) as number[]
    const out = w.map((wi, j) => {
      const i = j % F
      const v = Math.max(wi, 0)
      const lead = j < F ? v ** (2 - 1 / depth) : v ** (3 - 1 / depth)
      return lambda[i] * lead - (lambda[i] / rho[i]) * v ** 3
    })
    return tensor(out)
  }
}

/** Integrate both objectives' gain dynamics for every feature on a log-spaced time grid. */
export function linearSelfSupervision(input: LinearJepaInput): LinearJepaResult {
  const F = input.features.length
  const n = input.points ?? 160
  const t0 = 1e-3
  const times = [0, ...Array.from({ length: n }, (_, k) => t0 * (input.horizon / t0) ** (k / (n - 1)))]
  const start = new Array(2 * F).fill(input.init)
  const states = toArray(
    odeint(field(input.features, input.depth), start, times, { rtol: 1e-8, atol: 1e-12 }),
  ) as number[][]
  const series = (j: number) => states.map((row) => row[j] as number)
  const rho = input.features.map(regressionCoefficient)
  const maeLimit = rho.map((r) => r ** (input.depth / (input.depth + 1)))
  const jepaLimit = rho.map((r) => r ** input.depth)
  const mae = input.features.map((_, i) => series(i))
  const jepa = input.features.map((_, i) => series(F + i))
  const doubling = (path: number[]) => {
    const k = path.findIndex((w) => w >= 2 * input.init)
    return k < 0 ? Number.NaN : (times[k] as number)
  }
  return {
    times,
    mae,
    jepa,
    maeLimit,
    jepaLimit,
    maeDoublingTime: mae.map(doubling),
    jepaDoublingTime: jepa.map(doubling),
  }
}
