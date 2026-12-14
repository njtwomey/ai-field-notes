/**
 * The two Hamiltonian systems of this note, written as `SeparableSystem`s with closed-form velocities and forces, and
 * the runs its figures draw. The integration is the engine's: `symplecticStep` (with the `STORMER_VERLET` leapfrog,
 * `VELOCITY_VERLET` or symplectic Euler splitting) and `rkStep` (with the `EULER` or `RK4` tableau) from
 * `omai-engine/dynamics/ode`.
 *
 * - The Kepler problem, H = |p|²/2 − 1/|q| (units with G M = 1), started at pericentre of an orbit with semi-major axis
 *   1, so the period is 2π.
 * - The pendulum, H = p²/2 − cos q, many copies at once.
 */
import {
  EULER,
  RK4,
  rkStep,
  STORMER_VERLET,
  symplecticStep,
  VELOCITY_VERLET,
  type OdeVectorField,
  type SeparableSystem,
  type SplittingMethod,
} from 'omai-engine/dynamics/ode'
import { concat, neg, sin, sliceAxis, tensor, toFlat, type Value } from 'omai-engine/tensor'

/** The symplectic methods by name. */
export type SymplecticMethod = 'symplectic-euler' | 'leapfrog' | 'velocity-verlet'

/**
 * The splittings: leapfrog is drift–kick–drift (Störmer–Verlet in position form), velocity Verlet kick–drift–kick, and
 * symplectic Euler kick then drift.
 */
const SPLITTINGS: Record<SymplecticMethod, SplittingMethod> = {
  leapfrog: STORMER_VERLET,
  'velocity-verlet': VELOCITY_VERLET,
  'symplectic-euler': { name: 'symplectic-euler', drift: [0, 1], kick: [1, 0], order: 1 },
}

/** H = |p|²/2 − 1/|q|: the velocity p and the force −q/|q|³. */
export const KEPLER: SeparableSystem = {
  velocity: (p) => p,
  force: (q) => {
    const [x, y] = toFlat(q)
    const r = Math.hypot(x, y)
    const r3 = r * r * r
    return tensor([-x / r3, -y / r3])
  },
}

/** The first-order system of a separable system on x = (q, p) of length 2d: q′ = velocity(p), p′ = force(q). */
function firstOrder(system: SeparableSystem, d: number): OdeVectorField {
  return (_t, x) => concat([system.velocity(sliceAxis(x, 0, d, 2 * d)), system.force(sliceAxis(x, 0, 0, d))])
}

/** `steps` steps of size h of an explicit Runge–Kutta tableau from x0, every state flattened (x0 first). */
function rungeKuttaRun(f: OdeVectorField, tableau: typeof RK4, x0: number[], h: number, steps: number): number[] {
  let x: Value = tensor(x0)
  const out = [...x0]
  for (let k = 0; k < steps; k++) {
    x = rkStep(f, k * h, x, h, tableau)
    out.push(...toFlat(x))
  }
  return out
}

/** `steps` steps of size h of a symplectic splitting from (q0, p0), recording each state with `record`. */
function splittingRun(
  system: SeparableSystem,
  method: SplittingMethod,
  q0: number[],
  p0: number[],
  h: number,
  steps: number,
  record: (q: number[], p: number[]) => void,
) {
  let q: Value = tensor(q0)
  let p: Value = tensor(p0)
  record(q0, p0)
  for (let k = 0; k < steps; k++) {
    ;({ q, p } = symplecticStep(system, q, p, h, method))
    record(toFlat(q), toFlat(p))
  }
}

/** The pericentre start of a Kepler orbit with a = 1 and eccentricity e: q = (1 − e, 0), p = (0, √((1 + e)/(1 − e))). */
export function pericentreStart(e: number) {
  return { q0: [1 - e, 0], p0: [0, Math.sqrt((1 + e) / (1 - e))] }
}

/** The exact orbit: the ellipse with a = 1, eccentricity e and the mass at the origin, pericentre on the +x axis. */
export function exactEllipse(e: number, n = 240) {
  const b = Math.sqrt(1 - e * e)
  const s = Array.from({ length: n + 1 }, (_, i) => (2 * Math.PI * i) / n)
  return { x: s.map((E) => Math.cos(E) - e), y: s.map((E) => b * Math.sin(E)) }
}

export type KeplerRun = {
  /** Positions at every step. */
  x: number[]
  y: number[]
  /** H − H₀ and L − L₀ (angular momentum) at every step. */
  dE: number[]
  dL: number[]
  /** The argument of pericentre (the angle of the eccentricity vector), unwrapped, in degrees, at every step. */
  omega: number[]
  /** The pericentre point r_p (cos ω, sin ω) at the end of each whole period. */
  peri: { x: number[]; y: number[] }
}

/** Runs longer than this many steps are cut short (the figure says so). */
export const MAX_STEPS = 200_000

/**
 * The diagnostics of a run from its states: energy and angular-momentum errors, and the orbit's pericentre from the
 * eccentricity vector e = (v_y h − x/r, −v_x h − y/r), sampled every `per` steps.
 */
function diagnose(s: Float64Array | number[], H0: number, L0: number, per: number): KeplerRun {
  const run: KeplerRun = { x: [], y: [], dE: [], dL: [], omega: [], peri: { x: [], y: [] } }
  let prev = 0
  let turns = 0
  for (let i = 0; 4 * i < s.length; i++) {
    const [x, y, vx, vy] = [s[4 * i], s[4 * i + 1], s[4 * i + 2], s[4 * i + 3]]
    const r = Math.hypot(x, y)
    const L = x * vy - y * vx
    const ex = vy * L - x / r
    const ey = -vx * L - y / r
    const w = Math.atan2(ey, ex)
    // Unwrap: the eccentricity vector turns slowly, so a jump of more than π is a crossing of ±π.
    if (i > 0) turns += Math.round((prev - w) / (2 * Math.PI))
    prev = w
    run.x.push(x)
    run.y.push(y)
    run.dE.push((vx * vx + vy * vy) / 2 - 1 / r - H0)
    run.dL.push(L - L0)
    run.omega.push(((w + 2 * Math.PI * turns) * 180) / Math.PI)
    if (i > 0 && i % per === 0) {
      const rp = (L * L) / (1 + Math.hypot(ex, ey))
      run.peri.x.push(rp * Math.cos(w))
      run.peri.y.push(rp * Math.sin(w))
    }
  }
  return run
}

/**
 * The Kepler orbit from pericentre for `periods` periods with step h, by RK4 on the first-order system and by a
 * symplectic method, recording every step.
 */
export function keplerRuns(e: number, h: number, periods: number, method: SymplecticMethod) {
  const { q0, p0 } = pericentreStart(e)
  const steps = Math.min(MAX_STEPS, Math.round((periods * 2 * Math.PI) / h))
  const per = Math.max(1, Math.round((2 * Math.PI) / h))
  const H0 = (p0[1] * p0[1]) / 2 - 1 / q0[0]
  const L0 = q0[0] * p0[1]
  const rk = rungeKuttaRun(firstOrder(KEPLER, 2), RK4, [...q0, ...p0], h, steps)
  const sy: number[] = []
  splittingRun(KEPLER, SPLITTINGS[method], q0, p0, h, steps, (q, p) => sy.push(...q, ...p))
  return {
    steps,
    per,
    rk4: diagnose(rk, H0, L0, per),
    sympl: diagnose(sy, H0, L0, per),
  }
}

/**
 * A curve of `v` thinned for drawing: in each of `buckets` windows, the smallest and largest value, in step order, so
 * the band of an oscillating error survives the thinning.
 */
export function envelope(v: readonly number[], dt: number, buckets = 1200): { t: number[]; y: number[] } {
  const per = Math.max(1, Math.ceil(v.length / buckets))
  const t: number[] = []
  const y: number[] = []
  for (let s = 0; s < v.length; s += per) {
    let lo = s
    let hi = s
    for (let i = s; i < Math.min(v.length, s + per); i++) {
      if (v[i] < v[lo]) lo = i
      if (v[i] > v[hi]) hi = i
    }
    for (const i of lo <= hi ? [lo, hi] : [hi, lo]) {
      t.push(i * dt)
      y.push(v[i])
    }
  }
  return { t, y }
}

export type AreaMethod = 'euler' | 'rk4' | 'leapfrog'

/**
 * Many uncoupled pendulums as one separable system: H = Σⱼ pⱼ²/2 − cos qⱼ, so a whole set of starts is integrated by
 * one engine run.
 */
export const PENDULUMS: SeparableSystem = {
  velocity: (p) => p,
  force: (q) => neg(sin(q)),
}

/**
 * The pendulum flow of a set of starts for `steps` steps of size h: `out[k][j]` is start j after k steps, as [q, p].
 */
export function flowSet(method: AreaMethod, starts: readonly (readonly [number, number])[], h: number, steps: number) {
  const n = starts.length
  const q0 = starts.map((s) => s[0])
  const p0 = starts.map((s) => s[1])
  let q: number[]
  let p: number[]
  if (method === 'leapfrog') {
    q = []
    p = []
    splittingRun(PENDULUMS, STORMER_VERLET, q0, p0, h, steps, (qk, pk) => {
      q.push(...qk)
      p.push(...pk)
    })
  } else {
    const x = rungeKuttaRun(firstOrder(PENDULUMS, n), method === 'rk4' ? RK4 : EULER, [...q0, ...p0], h, steps)
    q = []
    p = []
    for (let k = 0; 2 * n * k < x.length; k++) {
      q.push(...x.slice(2 * n * k, 2 * n * k + n))
      p.push(...x.slice(2 * n * k + n, 2 * n * (k + 1)))
    }
  }
  const out: [number, number][][] = []
  for (let k = 0; k * n < q.length; k++) out.push(Array.from({ length: n }, (_, j) => [q[k * n + j], p[k * n + j]]))
  return out
}

/** The area of a closed polygon by the shoelace formula (positive anticlockwise). */
export function polygonArea(pts: readonly (readonly [number, number])[]): number {
  let s = 0
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) s += pts[j][0] * pts[i][1] - pts[i][0] * pts[j][1]
  return s / 2
}
