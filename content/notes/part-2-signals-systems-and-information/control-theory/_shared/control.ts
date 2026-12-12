/**
 * Small helpers for the control-theory figures: complex numbers, polynomials, frequency responses, simulation of
 * linear systems and the discrete Riccati equation, composed from omai-engine (systems, dynamics, linear algebra and
 * polynomials). Systems here are single-input single-output and of order at most six.
 */
import { dlqr as engineDlqr } from 'omai-engine/dynamics/control'
import { RK4, rkStep } from 'omai-engine/dynamics/ode'
import { eigvals } from 'omai-engine/numerics/linalg'
import { polyadd, polymul, polyroots } from 'omai-engine/numerics/polynomial'
import { bode as systemBode, c2dMatrices, freqresp, tf, tf2ss } from 'omai-engine/systems'
import { logspace as tensorLogspace, tensor, toArray, toFlat } from 'omai-engine/tensor'

export type Vec = number[]
export type Mat = number[][]

export const matvec = (a: Mat, x: Vec): Vec => a.map((row) => row.reduce((s, v, k) => s + v * x[k], 0))
export const dot = (a: Vec, b: Vec) => a.reduce((s, v, i) => s + v * b[i], 0)

// ---------------------------------------------------------------------------------------------------------------------
// Complex numbers

export type Complex = { re: number; im: number }
export const cx = (re: number, im = 0): Complex => ({ re, im })
export const cabs = (a: Complex) => Math.hypot(a.re, a.im)
export const carg = (a: Complex) => Math.atan2(a.im, a.re)

/** Complex numbers from parallel real and imaginary parts. */
const complexes = (re: ArrayLike<number>, im: ArrayLike<number>): Complex[] => Array.from(re, (r, i) => cx(r, im[i]))

// ---------------------------------------------------------------------------------------------------------------------
// Polynomials, as coefficient arrays with the highest power first: [1, 3, 2] is s² + 3s + 2. The engine's polynomial
// functions take the lowest power first, so these reverse on the way in and out.

const lowFirst = (p: Vec) => [...p].reverse()
const highFirst = (p: ArrayLike<number>) => Array.from(p).reverse()

export const polyMul = (a: Vec, b: Vec): Vec => highFirst(toFlat(polymul(lowFirst(a), lowFirst(b))))
export const polyAdd = (a: Vec, b: Vec): Vec => highFirst(toFlat(polyadd(lowFirst(a), lowFirst(b))))

/** All complex roots (eigenvalues of the companion matrix), with imaginary parts below 1e-7 set to zero. */
export function roots(p: Vec): Complex[] {
  let q = [...p]
  while (q.length > 1 && Math.abs(q[0]) < 1e-14) q = q.slice(1)
  if (q.length < 2) return []
  const r = polyroots(lowFirst(q))
  return complexes(toFlat(r.re), toFlat(r.im)).map((z) => (Math.abs(z.im) < 1e-7 ? cx(z.re) : z))
}

// ---------------------------------------------------------------------------------------------------------------------
// Transfer functions G(s) = num(s) / den(s), optionally with a time delay e^{-sτ}.

export type TF = { num: Vec; den: Vec; delay?: number }

/** G(jω) at each frequency, the rational part from the engine and the delay e^{-jωτ} applied on top. */
export function freqResponse(g: TF, ws: number[]): Complex[] {
  const { h } = freqresp(tf(g.num, g.den), ws)
  const tau = g.delay ?? 0
  return complexes(toFlat(h.re), toFlat(h.im)).map((v, i) => {
    if (!tau) return v
    const c = Math.cos(ws[i] * tau)
    const s = -Math.sin(ws[i] * tau)
    return cx(v.re * c - v.im * s, v.re * s + v.im * c)
  })
}

/** Magnitude in dB and continuous (unwrapped) phase in degrees over a frequency grid; a delay adds −ωτ to the phase. */
export function bode(g: TF, ws: number[]): { mag: number[]; phase: number[] } {
  const r = systemBode(tf(g.num, g.den), ws)
  const tau = g.delay ?? 0
  return {
    mag: toFlat(r.mag),
    phase: toFlat(r.phase).map((p, i) => p - (ws[i] * tau * 180) / Math.PI),
  }
}

export const logspace = (lo: number, hi: number, n: number) => toFlat(tensorLogspace(lo, hi, n))

// ---------------------------------------------------------------------------------------------------------------------
// State space

/** One classical Runge–Kutta step of dx/dt = f(x). */
export const rk4 = (f: (x: Vec) => Vec, x: Vec, dt: number): Vec =>
  toFlat(rkStep((_t, y) => tensor(f(toFlat(y))), 0, tensor(x), dt, RK4))

/**
 * Unit-step response of the negative-feedback loop y = L/(1+L) r, with L = K·G(s)·e^{-sτ}, simulated in the time
 * domain so that a delay needs no approximation. The input is held over each step of length dt, so the plant is
 * advanced by its exact zero-order-hold discretisation.
 */
export function feedbackStep(g: TF, gain: number, tEnd: number, dt: number): { t: number[]; y: number[] } {
  const ct = tf2ss(g.num, g.den)
  const zoh = c2dMatrices(ct.a, ct.b, ct.c, ct.d, dt)
  const A = toArray(zoh.a) as Mat
  const B = toFlat(zoh.b)
  const C = toFlat(zoh.c)
  const lag = Math.round((g.delay ?? 0) / dt)
  const buffer: number[] = new Array(lag).fill(0)
  let x = new Array(A.length).fill(0)
  const t: number[] = []
  const y: number[] = []
  const steps = Math.round(tEnd / dt)
  for (let k = 0; k <= steps; k++) {
    const yk = dot(C, x)
    t.push(k * dt)
    y.push(yk)
    const e = 1 - yk
    buffer.push(gain * e)
    const u = buffer.shift()!
    x = matvec(A, x).map((v, i) => v + B[i] * u)
    if (!Number.isFinite(yk) || Math.abs(yk) > 1e6) break
  }
  return { t, y }
}

// ---------------------------------------------------------------------------------------------------------------------
// Discrete-time linear-quadratic regulator

/** The discrete-time LQR: P solves P = Q + AᵀPA − AᵀPB(R + BᵀPB)⁻¹BᵀPA, and K = (R+BᵀPB)⁻¹BᵀPA. */
export function dlqr(A: Mat, B: Mat, Q: Mat, R: Mat): { P: Mat; K: Mat } {
  const { K, S } = engineDlqr(A, B, Q, R)
  return { P: toArray(S) as Mat, K: toArray(K) as Mat }
}

/** Eigenvalues of a real 2 × 2 matrix, the larger real part (then the positive imaginary part) first. */
export function eig2(m: Mat): Complex[] {
  const { re, im } = eigvals(m)
  return complexes(toFlat(re), toFlat(im)).sort((a, b) => b.re - a.re || b.im - a.im)
}

/** Format a complex number compactly, e.g. "−1.2 ± 0.5i" is left to callers; this gives "−1.2 + 0.5i". */
export function formatComplex(z: Complex, digits = 2): string {
  const re = z.re.toFixed(digits)
  if (Math.abs(z.im) < 10 ** -digits) return re
  return `${re} ${z.im < 0 ? '−' : '+'} ${Math.abs(z.im).toFixed(digits)}i`
}
