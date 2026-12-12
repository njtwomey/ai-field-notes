/**
 * The adjoint figure's computation, in the site's stage worker: gradients of L = x(T) with respect to the parameter μ of
 * the Van der Pol oscillator ẋ = v, v̇ = μ(1 − x²)v − x from x(0) = (2, 0), by the five methods of omai's
 * `compareGradientMethods` (through the solver's steps, forward sensitivities, and the backsolve, interpolated and
 * checkpointed adjoints), each with its work and memory. The reference is the forward-sensitivity gradient at tolerance
 * 1e-12. The figure also draws the forward solution and the state solved backwards from the computed x(T), which is
 * what the backsolve adjoint reconstructs.
 */
import { grad } from 'omai-engine/autodiff'
import { compareGradientMethods, forwardSensitivities, odeintAdjoint, solveIvp } from 'omai-engine/dynamics/ode'
import { concat, item, mul, sliceAxis, sub, sum, tensor, toArray, type Value } from 'omai-engine/tensor'

export type GradientMethod = 'direct' | 'forward' | 'backsolve' | 'interpolated' | 'checkpointed'

export interface AdjointInput {
  /** The Van der Pol parameter μ (0 gives the harmonic oscillator). */
  readonly mu: number
  /** The horizon T. */
  readonly horizon: number
  /** The relative tolerance of every solve (the absolute tolerance is a hundredth of it). */
  readonly rtol: number
}

export interface AdjointRow {
  readonly method: GradientMethod
  /** dL/dμ by this method, or null when its solve failed. */
  readonly gradient: number | null
  /** Field and vector-Jacobian evaluations, when the engine's comparison ran. */
  readonly nfev: number | null
  /** Floats kept between the forward and backward passes, when the engine's comparison ran. */
  readonly stored: number | null
}

export interface AdjointRun {
  readonly input: AdjointInput
  /** dL/dμ from forward sensitivities at tolerance 1e-12. */
  readonly reference: number
  readonly rows: AdjointRow[]
  /** The forward solution x(t) on [0, T]. */
  readonly forward: { readonly t: number[]; readonly x: number[] }
  /** x(t) solved backwards from the computed x(T), up to where it leaves |x| ≤ 4.5 or the solver stops. */
  readonly backward: { readonly t: number[]; readonly x: number[] }
  /** Whether the backward state solve stopped before t = 0. */
  readonly backwardFailed: boolean
}

const METHODS: GradientMethod[] = ['direct', 'forward', 'backsolve', 'interpolated', 'checkpointed']
const Y0 = [2, 0]
const POINTS = 241
const BOUND = 4.5

/** The Van der Pol field f(t, y, p) with y = (x, v) and p = (μ). */
function vanDerPol(_t: number, y: Value, p: Value): Value {
  const x = sliceAxis(y, 0, 0, 1)
  const v = sliceAxis(y, 0, 1, 2)
  return concat([v, sub(mul(mul(p, sub(1, mul(x, x))), v), x)], 0)
}

/** L = x(T): the first coordinate of the last state of the solution `[nt, 2]`. */
const loss = (ys: Value): Value => sum(sliceAxis(sliceAxis(ys, 0, 1, 2), 1, 0, 1))

const grid = (a: number, b: number) => Array.from({ length: POINTS }, (_, i) => a + ((b - a) * i) / (POINTS - 1))

/** x(t) at the requested times of one solve, cut where it leaves |x| ≤ BOUND. */
function path(t0: number, t1: number, y0: number[], mu: number, rtol: number) {
  try {
    const sol = solveIvp((t, y) => vanDerPol(t, y, tensor([mu])), [t0, t1], y0, {
      method: 'DOP853',
      rtol,
      atol: rtol / 100,
      tEval: grid(t0, t1),
    })
    const states = toArray(sol.y) as number[][]
    const t: number[] = []
    const x: number[] = []
    for (let i = 0; i < sol.t.length; i++) {
      const xi = states[i]?.[0] ?? Number.NaN
      if (!Number.isFinite(xi) || Math.abs(xi) > BOUND) break
      t.push(sol.t[i] ?? 0)
      x.push(xi)
    }
    return { t, x, complete: sol.success && t.length === sol.t.length && t.length === POINTS, last: states.at(-1) }
  } catch {
    return { t: [t0], x: [y0[0] ?? 0], complete: false, last: undefined }
  }
}

/** dL/dμ by backpropagating through the solver's steps alone, or null if the solve fails. */
function directGradient(input: AdjointInput): number | null {
  const { mu, horizon, rtol } = input
  try {
    const g = grad((p: Value) => {
      const sol = solveIvp((t, y) => vanDerPol(t, y, p), [0, horizon], Y0, {
        method: 'DOP853',
        rtol,
        atol: rtol / 100,
        tEval: [horizon],
      })
      const last = sol.ys[sol.ys.length - 1]
      if (last === undefined) throw new Error('no state at T')
      return sum(sliceAxis(last, 0, 0, 1))
    })(tensor([mu]))
    return item(sliceAxis(g, 0, 0, 1))
  } catch {
    return null
  }
}

/** dL/dμ by one adjoint variant alone (used when the comparison stops on a failed solve), or null if it fails. */
function adjointGradient(adjoint: 'backsolve' | 'interpolated' | 'checkpointed', input: AdjointInput): number | null {
  const { mu, horizon, rtol } = input
  try {
    const g = grad((p: Value) =>
      loss(odeintAdjoint(vanDerPol, Y0, [0, horizon], p, { rtol, atol: rtol / 100, adjoint })),
    )(tensor([mu]))
    return item(sliceAxis(g, 0, 0, 1))
  } catch {
    return null
  }
}

export function compareAdjoints(input: AdjointInput, progress: (fraction: number) => void): AdjointRun {
  const { mu, horizon, rtol } = input
  const sensitivity = (tol: number) => {
    const s = forwardSensitivities(vanDerPol, Y0, [0, horizon], [mu], { rtol: tol, atol: tol / 100 })
    // dp is [nt, n, np]: the entry of x at the last time.
    return s.dp.data[1 * 2 * 1 + 0] ?? Number.NaN
  }
  const reference = sensitivity(1e-12)
  progress(0.2)
  let rows: AdjointRow[]
  try {
    const estimates = compareGradientMethods(vanDerPol, Y0, [0, horizon], [mu], loss, { rtol, atol: rtol / 100 })
    rows = estimates.map((e) => ({
      method: e.method,
      gradient: e.params.data[0] ?? Number.NaN,
      nfev: e.nfev,
      stored: e.stored,
    }))
  } catch {
    // One of the adjoint solves failed (the backsolve, on strongly dissipative dynamics): each method alone.
    rows = METHODS.map((method) => ({
      method,
      gradient:
        method === 'forward'
          ? sensitivity(rtol)
          : method === 'direct'
            ? directGradient(input)
            : adjointGradient(method, input),
      nfev: null,
      stored: null,
    }))
  }
  progress(0.8)
  const forward = path(0, horizon, Y0, mu, rtol)
  const end = forward.last ?? Y0
  const backward = path(horizon, 0, end, mu, rtol)
  progress(1)
  return {
    input,
    reference,
    rows,
    forward: { t: forward.t, x: forward.x },
    backward: { t: backward.t, x: backward.x },
    backwardFailed: !backward.complete,
  }
}
