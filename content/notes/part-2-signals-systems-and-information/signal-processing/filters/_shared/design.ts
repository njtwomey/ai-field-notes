/**
 * Filter-design helpers for the filters notes: window-method FIR design, Kaiser's formulas, IIR low-pass design from
 * analog prototypes by the bilinear transform, and group delay. Frequencies are in radians per sample, ω ∈ [0, π].
 * The designs are omai-engine's scipy.signal ports (firwin, kaiser_beta, kaiserord, butter, cheby1, cheby2,
 * freqz, lfilter), wrapped to take frequencies in radians per sample and return plain arrays.
 */
import { freqz as systemFreqz } from 'omai-engine/systems'
import {
  buttap,
  butter,
  cheb1ap,
  cheb2ap,
  cheby1,
  cheby2,
  firwin,
  kaiserBeta as betaOf,
  kaiserord,
  lfilter,
} from 'omai-engine/signal'
import { absComplex, angle, toFlat } from 'omai-engine/tensor'

type C = { re: number; im: number }
const c = (re: number, im = 0): C => ({ re, im })
const add = (a: C, b: C): C => c(a.re + b.re, a.im + b.im)
const div = (a: C, b: C): C => {
  const d = b.re * b.re + b.im * b.im
  return c((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d)
}
const scale = (a: C, k: number): C => c(a.re * k, a.im * k)
const expi = (t: number): C => c(Math.cos(t), Math.sin(t))
type Parts = { readonly re: ArrayLike<number>; readonly im: ArrayLike<number> }
/** Complex numbers held as parallel parts (omai's layout), as a list of { re, im }. */
const points = (z: Parts): C[] => Array.from(z.re, (re, i) => ({ re, im: z.im[i] }))

/** The window names the filters notes use (scipy.signal.get_window names, plus 'rectangular' and 'triangular'). */
export type WindowName =
  | 'rectangular'
  | 'boxcar'
  | 'hann'
  | 'hamming'
  | 'blackman'
  | 'blackmanharris'
  | 'nuttall'
  | 'flattop'
  | 'bartlett'
  | 'triangular'

export type Zpk = { zeros: C[]; poles: C[]; gain: number }
export type Tf = { b: number[]; a: number[] }

/** Normalised analog low-pass prototypes (cutoff 1 rad/s), as scipy.signal.buttap, cheb1ap and cheb2ap. */
export function analogPrototype(family: 'butter' | 'cheby1' | 'cheby2', order: number, ripple = 1, stop = 40): Zpk {
  const p = family === 'butter' ? buttap(order) : family === 'cheby1' ? cheb1ap(order, ripple) : cheb2ap(order, stop)
  return { zeros: points(p.zeros), poles: points(p.poles), gain: p.gain }
}

/**
 * Digital low-pass IIR filter with cutoff ω_c (rad/sample): prototype → frequency scaling to the pre-warped analog
 * cutoff Ω_c = 2 tan(ω_c / 2) → bilinear transform s = 2 (z − 1)/(z + 1). For Butterworth ω_c is the −3 dB point; for
 * Chebyshev I the passband edge; for Chebyshev II the stopband edge.
 */
export function iirLowpass(
  family: 'butter' | 'cheby1' | 'cheby2',
  order: number,
  cutoff: number,
  ripple = 1,
  stop = 40,
) {
  // omai (as scipy) takes the cutoff as a fraction of the Nyquist frequency π.
  const wn = cutoff / Math.PI
  const tf =
    family === 'butter' ? butter(order, wn) : family === 'cheby1' ? cheby1(order, ripple, wn) : cheby2(order, stop, wn)
  const zpk =
    family === 'butter'
      ? butter(order, wn, { output: 'zpk' })
      : family === 'cheby1'
        ? cheby1(order, ripple, wn, { output: 'zpk' })
        : cheby2(order, stop, wn, { output: 'zpk' })
  return { b: toFlat(tf.num), a: toFlat(tf.den), zeros: points(zpk.zeros), poles: points(zpk.poles) }
}

/** Window-method low-pass FIR of `taps` coefficients and cutoff ω_c, scaled to unit gain at DC (scipy.signal.firwin). */
export function firLowpass(taps: number, cutoff: number, win: WindowName | { kaiser: number } = 'hamming'): number[] {
  const window =
    typeof win !== 'string'
      ? (['kaiser', win.kaiser] as const)
      : win === 'rectangular'
        ? 'boxcar'
        : win === 'triangular'
          ? 'triang'
          : win
  return toFlat(firwin(taps, cutoff / Math.PI, { window }))
}

/** Kaiser's β for a stopband attenuation of A dB (scipy.signal.kaiser_beta). */
export const kaiserBeta = (attenuation: number): number => betaOf(attenuation)

/** Kaiser's estimate of the number of taps for attenuation A dB and transition width Δω rad/sample (scipy.signal.kaiserord). */
export const kaiserTaps = (attenuation: number, width: number) => kaiserord(attenuation, width / Math.PI).numtaps

/**
 * Group delay τ(ω) = −dφ/dω in samples, from τ = Re{ Σ n b[n] e^{−iωn} / B(e^{iω}) } − Re{ Σ n a[n] e^{−iωn} / A(e^{iω}) }.
 * Kept by hand: omai's groupDelay (scipy's B(z) A*(1/z) form) loses the passband delay of high-order narrow designs
 * (Chebyshev II, order 10, cutoff 0.05π: 1.3 samples at DC against 22.5 from the poles and zeros).
 */
export function groupDelay(b: number[], a: number[] = [1], omega: number[]): number[] {
  const at = (coef: number[], w: number, weighted: boolean) =>
    coef.reduce((acc, v, n) => add(acc, scale(expi(-w * n), weighted ? n * v : v)), c(0))
  return omega.map((w) => {
    const tb = div(at(b, w, true), at(b, w, false)).re
    const ta = div(at(a, w, true), at(a, w, false)).re
    return tb - ta
  })
}

/** Decibels, 20 log₁₀ of a magnitude, floored at `floor` dB so zeros stay finite. */
export const db = (magnitude: number, floor = -200) => Math.max(floor, 20 * Math.log10(Math.max(magnitude, 1e-300)))

/** The difference equation a[0] y[n] = Σ b[k] x[n−k] − Σ_{k≥1} a[k] y[n−k], from rest (scipy.signal.lfilter). */
export const applyFilter = (b: number[], a: number[], x: ArrayLike<number>): number[] =>
  toFlat(lfilter(b, a, Array.from(x)))

/**
 * Frequency response H(e^{iω}) = B(e^{iω}) / A(e^{iω}) at `count` frequencies ω from 0 to π inclusive
 * (scipy.signal.freqz with include_nyquist): ω, |H| and the wrapped phase ∠H in radians.
 */
export function response(b: number[], a: number[] = [1], count = 512) {
  const h = systemFreqz(b, a, count, { includeNyquist: true })
  return {
    omega: toFlat(h.w),
    magnitude: toFlat(absComplex(h.h)),
    phase: toFlat(angle(h.h)),
  }
}
