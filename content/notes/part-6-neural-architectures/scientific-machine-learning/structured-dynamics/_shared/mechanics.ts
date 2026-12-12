/**
 * The mechanical systems the structured-dynamics figures learn, with the truths their captions quote, and seeded
 * training sets sampled from their trajectories (figure-specific code composed from engine calls).
 *
 * - The pendulum with unit mass, length and gravity: H(q, p) = p²/2 + 1 − cos q, so dq/dt = p and dp/dt = −sin q.
 * - The bead sliding without friction on the wire y = x²/2 under unit gravity: L(x, v) = ½(1 + x²)v² − x²/2, so the
 *   momentum is (1 + x²)v and the acceleration is −x(1 + v²)/(1 + x²).
 */
import { odeSolver } from 'omai-engine/dynamics/ode'
import { Generator, keyFromPath } from 'omai-engine/random'
import {
  add,
  concat,
  div,
  item,
  mul,
  neg,
  sin,
  sliceAxis,
  square,
  sub,
  tensor,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

/** States and their time derivatives, one row per observation, with the noise already added. */
export interface PhaseSamples {
  readonly states: number[][]
  readonly derivatives: number[][]
}

/** The pendulum's energy H(q, p) = p²/2 + 1 − cos q. */
export const pendulumEnergy = (q: number, p: number) => 0.5 * p * p + 1 - Math.cos(q)

/** The pendulum's Hamiltonian field (dq/dt, dp/dt) = (p, −sin q) on states `[B, 2]`. */
export const pendulumField = (_t: number, y: Value): Value =>
  concat([sliceAxis(y, -1, 1, 2), neg(sin(sliceAxis(y, -1, 0, 1)))], -1)

/** A tight reference solve of a field from one state `[n]`, at the given times: one row per time. */
export function referenceSolve(
  field: (t: number, y: Value) => Value,
  start: readonly number[],
  times: readonly number[],
) {
  const states = odeSolver('DOP853', { rtol: 1e-10, atol: 1e-10 })(field, tensor([...start]), times)
  return states.map((s) => Array.from(toFlat(s)))
}

/**
 * Observations of the pendulum: `paths` trajectories, each started at the bottom (q = 0) with an energy drawn
 * uniformly from `energies` and moving right, observed `perPath` times `spacing` apart. Each observed state and
 * each time derivative carries independent Gaussian noise of standard deviation `noise`.
 */
export function pendulumSamples(options: {
  readonly seed: number
  readonly paths: number
  readonly perPath: number
  readonly spacing: number
  readonly noise: number
  readonly energies: readonly [number, number]
}): PhaseSamples {
  const { seed, paths, perPath, spacing, noise, energies } = options
  const draw = new Generator(keyFromPath(seed, 1))
  const starts = Array.from({ length: paths }, () => {
    const e = energies[0] + (energies[1] - energies[0]) * item(draw.uniform([]))
    return [0, Math.sqrt(2 * e)]
  })
  const times = Array.from({ length: perPath }, (_, j) => j * spacing)
  const solved = odeSolver('DOP853', { rtol: 1e-9, atol: 1e-9 })(pendulumField, tensor(starts), times)
  const z = toFlat(new Generator(keyFromPath(seed, 2)).normal([paths * perPath, 4]))
  const states: number[][] = []
  const derivatives: number[][] = []
  let k = 0
  for (const s of solved) {
    const flat = toFlat(s)
    for (let i = 0; i < paths; i++, k++) {
      const q = flat[2 * i] ?? 0
      const p = flat[2 * i + 1] ?? 0
      states.push([q + noise * (z[4 * k] ?? 0), p + noise * (z[4 * k + 1] ?? 0)])
      derivatives.push([p + noise * (z[4 * k + 2] ?? 0), -Math.sin(q) + noise * (z[4 * k + 3] ?? 0)])
    }
  }
  return { states, derivatives }
}

/** The bead's Lagrangian L(x, v) = ½(1 + x²)v² − x²/2, elementwise in x and v. */
export const beadLagrangian = (q: Value, qdot: Value): Value =>
  sub(mul(mul(add(square(q), 1), square(qdot)), 0.5), mul(square(q), 0.5))

/** The bead's energy E = ½(1 + x²)v² + x²/2. */
export const beadEnergy = (x: number, v: number) => 0.5 * (1 + x * x) * v * v + 0.5 * x * x

/** The bead's acceleration from the Euler-Lagrange equation, −x(1 + v²)/(1 + x²). */
export const beadAcceleration = (x: number, v: number) => (-x * (1 + v * v)) / (1 + x * x)

/**
 * The bead's field (dx/dt, dv/dt) = (v, −x(1 + v²)/(1 + x²)) on states `[..., 2]`: the Euler-Lagrange equation of
 * {@link beadLagrangian} (the engine's `lagrangianField` of it gives the same values).
 */
export const beadField = (_t: number, y: Value): Value => {
  const x = sliceAxis(y, -1, 0, 1)
  const v = sliceAxis(y, -1, 1, 2)
  return concat([v, div(neg(mul(x, add(square(v), 1))), add(square(x), 1))], -1)
}

/**
 * Observations of the bead: `paths` trajectories started at x = 0 with an energy drawn uniformly from `energies`,
 * observed `perPath` times `spacing` apart, as states (x, v) and accelerations, with Gaussian noise of standard
 * deviation `noise` on each.
 */
export function beadSamples(options: {
  readonly seed: number
  readonly paths: number
  readonly perPath: number
  readonly spacing: number
  readonly noise: number
  readonly energies: readonly [number, number]
}): { readonly states: number[][]; readonly accelerations: number[] } {
  const { seed, paths, perPath, spacing, noise, energies } = options
  const draw = new Generator(keyFromPath(seed, 3))
  const z = toFlat(new Generator(keyFromPath(seed, 4)).normal([paths * perPath, 3]))
  const times = Array.from({ length: perPath }, (_, j) => j * spacing)
  const states: number[][] = []
  const accelerations: number[] = []
  let k = 0
  for (let i = 0; i < paths; i++) {
    const e = energies[0] + (energies[1] - energies[0]) * item(draw.uniform([]))
    const rows = referenceSolve((t, y) => beadField(t, y), [0, Math.sqrt(2 * e)], times)
    for (const [x = 0, v = 0] of rows) {
      states.push([x + noise * (z[3 * k] ?? 0), v + noise * (z[3 * k + 1] ?? 0)])
      accelerations.push(beadAcceleration(x, v) + noise * (z[3 * k + 2] ?? 0))
      k++
    }
  }
  return { states, accelerations }
}
