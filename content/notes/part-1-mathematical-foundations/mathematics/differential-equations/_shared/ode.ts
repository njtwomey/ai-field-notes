import { type FieldArrow, fieldArrows } from 'omai-render/charts'
import { classifyFixedPoint } from 'omai-engine/dynamics'
import { solveIvp } from 'omai-engine/dynamics/ode'
import { tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

export type Vec = number[]
/** Right-hand side of ẋ = f(t, x). */
export type Rhs = (t: number, x: Vec) => Vec

/**
 * Integrate from (t0, x0) to t1 with `n` RK4 steps (t1 may be earlier than t0), backed by omai-engine/dynamics/ode.
 * Stops early if the state leaves the box |x_i| ≤ `bound`.
 */
export function integrate(f: Rhs, x0: Vec, t0: number, t1: number, n: number, bound = 1e3) {
  const stepSize = Math.abs(t1 - t0) / n
  if (stepSize === 0) return { ts: [t0], xs: [x0] }
  const fTensor = (t: number, x: Value) => tensor(f(t, toFlat(x)))
  try {
    const sol = solveIvp(fTensor, [t0, t1], tensor(x0), { method: 'RK4', dt: stepSize })
    const allTs = sol.t
    const allXs = toArray(sol.y) as number[][]
    const ts: number[] = []
    const xs: number[][] = []
    for (let i = 0; i < allTs.length; i++) {
      const state = allXs[i]
      if (!state.every((v) => Number.isFinite(v) && Math.abs(v) <= bound)) break
      ts.push(allTs[i])
      xs.push(state)
    }
    return { ts, xs }
  } catch {
    return { ts: [t0], xs: [x0] }
  }
}

/**
 * A direction field: at the centre of each cell of an nx × ny grid, a short arrow along f. Lengths are normalised in
 * grid units so the field shows direction only; `scale` is the arrow length as a fraction of the grid spacing. Draw it
 * with omai-render's `vectorField` (`head: 0` for a slope field of ẋ = g(t, x), with f = (t, x) ↦ [1, g(t, x)]).
 */
export function directionField(
  f: (x: number, y: number) => readonly [number, number],
  [x0, x1]: readonly [number, number],
  [y0, y1]: readonly [number, number],
  nx: number,
  ny: number,
  { scale = 0.7 }: { scale?: number } = {},
): FieldArrow[] {
  const dx = (x1 - x0) / nx
  const dy = (y1 - y0) / ny
  return fieldArrows(f, { x: [x0 + dx / 2, x1 - dx / 2], y: [y0 + dy / 2, y1 - dy / 2], n: [nx, ny], scale })
}

export type Mat2 = [[number, number], [number, number]]

/** The name of each kind of equilibrium omai-engine's classifyFixedPoint reports, as the figures write it. */
const KINDS: Record<string, string> = {
  saddle: 'saddle',
  center: 'centre',
  degenerate: 'degenerate (a zero eigenvalue)',
  'stable-node': 'stable node',
  'unstable-node': 'unstable node',
  'stable-spiral': 'stable spiral',
  'unstable-spiral': 'unstable spiral',
}

/**
 * Eigenvalues of a 2×2 matrix as (re, im) pairs (real ones largest first, a complex pair with +i first) and the name
 * of the phase portrait they give, from omai-engine's classifyFixedPoint.
 */
export function classify2(m: Mat2) {
  const [[a, b], [c, d]] = m
  const { type, eigenvalues } = classifyFixedPoint(m)
  const values = eigenvalues.re
    .map((re, i): [number, number] => [re, eigenvalues.im[i] ?? 0])
    .sort((p, q) => q[0] - p[0] || q[1] - p[1])
  return { tr: a + d, det: a * d - b * c, values, kind: KINDS[type] ?? type }
}

/** Format an eigenvalue pair (re, im) as "a ± bi" or "a". */
export function formatEig([re, im]: [number, number], fmt: (v: number) => string) {
  return Math.abs(im) < 1e-9 ? fmt(re) : `${fmt(re)} ${im < 0 ? '−' : '+'} ${fmt(Math.abs(im))}i`
}
