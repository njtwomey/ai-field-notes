/**
 * The nearly-constant-velocity model with continuous white-noise acceleration (Bar-Shalom, Li and Kirubarajan 2001,
 * §6.2.2) in d dimensions, observed through noisy positions, as the engine's linear-Gaussian model. The state is
 * (p_1 … p_d, v_1 … v_d), positions first; per axis F = [[1, Δt], [0, 1]] and Q = q [[Δt³/3, Δt²/2], [Δt²/2, Δt]]; the
 * prior covariance is diagonal. (Gap DY-3: the engine has no builder of this model yet.)
 */
import type { LinearGaussianModel } from 'omai-engine/dynamics/filtering'

export type ConstantVelocityOptions = {
  /** Spatial dimensions (default 2). */
  dim?: number
  /** Time step between observations (default 1). */
  dt?: number
  /** Spectral density q of the white-noise acceleration, per axis (default 1). */
  processNoise?: number
  /** Standard deviation of each position measurement (default 1). */
  measurementStd?: number
  /** Mean of the initial state, 2d values, positions first (default at rest at the origin). */
  initialMean?: readonly number[]
  /** Standard deviation of each initial position (default 10) and velocity (default 1). */
  initialPositionStd?: number
  initialVelocityStd?: number
}

export function constantVelocityModel(options: ConstantVelocityOptions = {}): LinearGaussianModel {
  const {
    dim = 2,
    dt = 1,
    processNoise = 1,
    measurementStd = 1,
    initialPositionStd = 10,
    initialVelocityStd = 1,
  } = options
  const n = 2 * dim
  const zeros = () => Array.from({ length: n }, () => new Array<number>(n).fill(0))
  const F = zeros()
  const Q = zeros()
  const P0 = zeros()
  for (let i = 0; i < dim; i++) {
    const p = i
    const v = dim + i
    F[p][p] = 1
    F[p][v] = dt
    F[v][v] = 1
    Q[p][p] = (processNoise * dt ** 3) / 3
    Q[p][v] = Q[v][p] = (processNoise * dt ** 2) / 2
    Q[v][v] = processNoise * dt
    P0[p][p] = initialPositionStd ** 2
    P0[v][v] = initialVelocityStd ** 2
  }
  const H = Array.from({ length: dim }, (_, i) => Array.from({ length: n }, (_, j) => (j === i ? 1 : 0)))
  const R = Array.from({ length: dim }, (_, i) =>
    Array.from({ length: dim }, (_, j) => (i === j ? measurementStd ** 2 : 0)),
  )
  const x0 = options.initialMean ? [...options.initialMean] : new Array<number>(n).fill(0)
  if (x0.length !== n) throw new Error(`constantVelocityModel: initialMean has ${x0.length} values for a state of ${n}`)
  return { F, H, Q, R, x0, P0 }
}
