/**
 * The SINDy figure's data and fits (figure-specific code composed from engine calls): a Lorenz trajectory from the
 * engine's `lorenzField`, Gaussian measurement noise, central-difference derivatives, the engine's quadratic
 * `polynomialLibrary` and `stlsq`, and a rollout of a recovered model with the engine's RK4.
 */
import { lorenzField, polynomialLibrary, stlsq } from 'omai-engine/dynamics'
import { odeSolver } from 'omai-engine/dynamics/ode'
import { Generator, keyFromPath } from 'omai-engine/random'
import { matmul, tensor, toFlat, transpose, type Value } from 'omai-engine/tensor'

/** The Lorenz system with σ = 10, ρ = 28, β = 8/3 from (−8, 8, 27): dx/dt = σ(y − x), dy/dt = x(ρ − z) − y, dz/dt = xy − βz. */
export const LORENZ_START: [number, number, number] = [-8, 8, 27]
/** The true coefficients in the library order 1, x, y, z, x², xy, xz, y², yz, z² (one row per equation). */
export const LORENZ_TRUTH: number[][] = [
  [0, -10, 10, 0, 0, 0, 0, 0, 0, 0],
  [0, 28, -1, 0, 0, 0, -1, 0, 0, 0],
  [0, 0, 0, -8 / 3, 0, 1, 0, 0, 0, 0],
]
export const LIBRARY = polynomialLibrary(3, 2)
/** Library names with the states called x, y, z. */
export const TERM_NAMES = LIBRARY.names.map((n) =>
  n.replace(/x0/g, 'x').replace(/x1/g, 'y').replace(/x2/g, 'z').replace(/ /g, ''),
)

export interface LorenzData {
  /** Noisy states `[m][3]` every `dt`. */
  readonly states: number[][]
  /** Library rows and central-difference derivatives at the interior samples. */
  readonly theta: number[][]
  readonly derivatives: number[][]
}

/** `count` noisy samples of the Lorenz trajectory every `dt`, with noise of standard deviation `noise` on each coordinate. */
export function lorenzData(options: {
  readonly noise: number
  readonly dt: number
  readonly count: number
  readonly seed: number
}): LorenzData {
  const { noise, dt, count, seed } = options
  const times = Array.from({ length: count }, (_, i) => i * dt)
  const clean = odeSolver('DOP853', { rtol: 1e-9, atol: 1e-9 })(lorenzField(), tensor(LORENZ_START), times)
  const z = toFlat(new Generator(keyFromPath(seed, 1)).normal([count, 3]))
  const states = clean.map((s, i) => Array.from(toFlat(s), (v, j) => v + noise * (z[3 * i + j] ?? 0)))
  const theta: number[][] = []
  const derivatives: number[][] = []
  for (let i = 1; i < count - 1; i++) {
    const before = states[i - 1] ?? []
    const after = states[i + 1] ?? []
    derivatives.push([0, 1, 2].map((j) => ((after[j] ?? 0) - (before[j] ?? 0)) / (2 * dt)))
    theta.push(Array.from(toFlat(LIBRARY.features(tensor(states[i] ?? [0, 0, 0])))))
  }
  return { states, theta, derivatives }
}

/** STLSQ coefficients `[3][10]` at a threshold (threshold 0 gives the ridge least-squares fit). */
export function sindyFit(data: LorenzData, threshold: number): number[][] {
  const c = toFlat(stlsq(data.theta, data.derivatives, { threshold }))
  return [0, 1, 2].map((e) => Array.from(c.slice(10 * e, 10 * e + 10)))
}

/** A rollout of the model dx/dt = Ξ θ(x) with RK4 from `start` at `times`; rows past |1000| become NaN. */
export function rolloutSindy(coefficients: number[][], start: readonly number[], times: readonly number[], dt: number) {
  const xi = transpose(tensor(coefficients))
  const field = (_t: number, y: Value) => matmul(LIBRARY.features(y), xi)
  try {
    let gone = false
    return odeSolver('RK4', { dt })(field, tensor([...start]), times).map((s) => {
      const row = Array.from(toFlat(s))
      if (!gone && !row.every((v) => Math.abs(v) < 1000)) gone = true
      return gone ? [Number.NaN, Number.NaN, Number.NaN] : row
    })
  } catch {
    return times.map(() => [Number.NaN, Number.NaN, Number.NaN])
  }
}
