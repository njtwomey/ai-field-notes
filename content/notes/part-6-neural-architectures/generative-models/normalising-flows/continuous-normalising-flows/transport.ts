/**
 * The continuous-normalising-flow figure's flow: an autonomous 2-D velocity field with a closed-form Jacobian,
 * f(x) = (a x₁ exp(−x₁²/2), b (x₁²/2 − 1) − c x₂), which pushes a standard normal cloud apart along x₁ into two
 * lobes and bends them upwards over t ∈ [0, 1]. Every curve is integrated with the engine's `odeint`. The density at time t on a grid
 * comes from integrating each grid point backwards to t = 0 while accumulating the trace (the instantaneous change of
 * variables); particles and one trajectory are integrated forwards, the trajectory with its exact log-density and
 * Hutchinson estimates of it.
 */
import { odeint } from 'omai-engine/dynamics/ode'
import { keyFromPath, normal } from 'omai-engine/random'
import {
  add,
  concat,
  exp,
  mul,
  neg,
  sign,
  sliceAxis,
  square,
  sub,
  tensor,
  toArray,
  type Value,
} from 'omai-engine/tensor'

/** The field's strengths: a splits along x₁, b bends, c contracts x₂. */
export interface FieldParams {
  readonly a: number
  readonly b: number
  readonly c: number
}

/** The plotted window is [-BOX, BOX]². */
export const BOX = 3.5
const LOG_2PI = Math.log(2 * Math.PI)
const OPTIONS = { method: 'RK45' as const, rtol: 1e-6, atol: 1e-8 }

/** log N(x; 0, I) in two dimensions. */
export const baseLogDensity = (x1: number, x2: number): number => -LOG_2PI - 0.5 * (x1 * x1 + x2 * x2)

/** f(x) for rows [n, 2]. */
function velocity(p: FieldParams, x: Value): Value {
  const x1 = sliceAxis(x, -1, 0, 1)
  const x2 = sliceAxis(x, -1, 1, 2)
  const bump = exp(mul(square(x1), -0.5))
  return concat([mul(mul(x1, bump), p.a), sub(mul(sub(mul(square(x1), 0.5), 1), p.b), mul(x2, p.c))], -1)
}

/** The Jacobian's entries ∂f₁/∂x₁ = a (1 − x₁²) exp(−x₁²/2), ∂f₂/∂x₁ = b x₁ and ∂f₂/∂x₂ = −c, rows [n, 1] each. */
function jacobian(p: FieldParams, x: Value): { j11: Value; j21: Value; j22: number } {
  const x1 = sliceAxis(x, -1, 0, 1)
  const sq = square(x1)
  return { j11: mul(mul(sub(1, sq), exp(mul(sq, -0.5))), p.a), j21: mul(x1, p.b), j22: -p.c }
}

/** tr ∂f/∂x, rows [n, 1]. */
function divergence(p: FieldParams, x: Value): Value {
  return add(jacobian(p, x).j11, -p.c)
}

/** The divergence at one point, for readouts. */
export function divergenceAt(p: FieldParams, x1: number, _x2: number): number {
  return p.a * (1 - x1 * x1) * Math.exp(-0.5 * x1 * x1) - p.c
}

/** Output times 0, 1/(n − 1), …, 1. */
export const frameTimes = (n: number): number[] => Array.from({ length: n }, (_, k) => k / (n - 1))

/**
 * The density p_t on a grid at every frame time, by integrating each grid point x backwards, dy/ds = −f(y), while
 * accumulating L(s) = ∫ tr ∂f/∂x ds: log p_t(x) = log N(y(t)) − L(t).
 *
 * @returns The grid coordinates and, per frame, rows of p_t (row i at grid[i] on the second axis).
 */
export function densityFrames(p: FieldParams, times: readonly number[], size: number) {
  const grid = Array.from({ length: size }, (_, i) => -BOX + ((i + 0.5) * 2 * BOX) / size)
  const start = tensor(grid.flatMap((gy) => grid.map((gx) => [gx, gy, 0])))
  const field = (_t: number, y: Value): Value => {
    const x = sliceAxis(y, -1, 0, 2)
    return concat([neg(velocity(p, x)), divergence(p, x)], -1)
  }
  const states = toArray(odeint(field, start, times, OPTIONS)) as number[][][]
  const frames = states.map((rows) =>
    grid.map((_, i) =>
      grid.map((__, j) => {
        const [y1 = 0, y2 = 0, l = 0] = rows[i * size + j] ?? []
        return Math.exp(baseLogDensity(y1, y2) - l)
      }),
    ),
  )
  return { grid, frames }
}

/** Standard normal particles carried forwards: positions [frame][particle] = [x₁, x₂]. */
export function particleFrames(p: FieldParams, times: readonly number[], n: number, seed: number): number[][][] {
  const z = normal(keyFromPath(seed, 7, 1), [n, 2])
  return toArray(odeint((_t, y) => velocity(p, y), z, times, OPTIONS)) as number[][][]
}

/** Noise for Hutchinson's estimator. */
export type Noise = 'gaussian' | 'rademacher'

/**
 * One trajectory from x₀ with its log-density, log p_t(x(t)) = log N(x₀) − ∫ tr ∂f/∂x dt, and `draws` Hutchinson
 * estimates of it, each with its own noise vector ε held fixed along the path (as FFJORD does): the trace is replaced
 * by εᵀ (∂f/∂x) ε.
 */
export function trajectory(
  p: FieldParams,
  x0: readonly [number, number],
  times: readonly number[],
  draws: number,
  noise: Noise,
  seed: number,
) {
  const raw = normal(keyFromPath(seed, 7, 2), [draws, 2])
  const eps = toArray(noise === 'rademacher' ? sign(raw) : raw) as number[][]
  const e1 = tensor([eps.map((e) => e[0] ?? 0)])
  const e2 = tensor([eps.map((e) => e[1] ?? 0)])
  const field = (_t: number, y: Value): Value => {
    const x = sliceAxis(y, -1, 0, 2)
    const { j11, j21, j22 } = jacobian(p, x)
    // εᵀ J ε = J₁₁ ε₁² + J₂₁ ε₁ ε₂ + J₂₂ ε₂² (J₁₂ = 0), one column per draw.
    const quad = add(add(mul(j11, square(e1)), mul(j21, mul(e1, e2))), mul(square(e2), j22))
    return concat([velocity(p, x), add(j11, j22), quad], -1)
  }
  const start = tensor([[x0[0], x0[1], 0, ...eps.map(() => 0)]])
  const states = toArray(odeint(field, start, times, OPTIONS)) as number[][][]
  const base = baseLogDensity(x0[0], x0[1])
  const rows = states.map((s) => s[0] ?? [])
  return {
    path: rows.map((r) => [r[0] ?? 0, r[1] ?? 0] as [number, number]),
    logDensity: rows.map((r) => base - (r[2] ?? 0)),
    estimates: eps.map((_, k) => rows.map((r) => base - (r[3 + k] ?? 0))),
    noise: eps,
  }
}

/** The mean of a set of numbers. */
export const meanOf = (v: readonly number[]): number => (v.length ? v.reduce((s, x) => s + x, 0) / v.length : 0)
