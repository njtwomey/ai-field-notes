/**
 * The winding machine of Sanderson's Fourier-transform video, composed from omai-engine calls: sampled signals, the
 * wound-up graph g(t) e^{−2πi f t}, its centre of mass, the transform over a band of winding frequencies (a zoom FFT),
 * and a low-pass filter that zeroes the transform above a cutoff and inverts it.
 */

import { irfft, rfft, rfftfreq, zoomFft } from 'omai-engine/numerics/fourier'
import { absComplex, toFlat } from 'omai-engine/tensor'

/** Samples per second used to stand in for the continuous signal. */
export const FS = 200

/** The signals of the winding machine. */
export type SignalId = 'shifted3' | 'zero3' | 'two' | 'mix'

export const SIGNALS: Record<SignalId, { label: string; g: (t: number) => number }> = {
  shifted3: { label: '3 Hz, shifted up', g: (t) => 1 + Math.cos(2 * Math.PI * 3 * t) },
  zero3: { label: '3 Hz, zero mean', g: (t) => Math.cos(2 * Math.PI * 3 * t) },
  two: { label: '2 Hz', g: (t) => Math.cos(2 * Math.PI * 2 * t) },
  mix: { label: '2 Hz + 3 Hz', g: (t) => Math.cos(2 * Math.PI * 2 * t) + Math.cos(2 * Math.PI * 3 * t) },
}

/** The sample times t_n = n / FS, n = 0 … N − 1, covering [0, T) with N = round(T · FS). */
export function sampleTimes(duration: number): number[] {
  const n = Math.max(2, Math.round(duration * FS))
  return Array.from({ length: n }, (_, i) => i / FS)
}

/** The wound-up graph: the points g(t_n) e^{−2πi f t_n} as x (real) and y (imaginary) coordinates. */
export function wind(t: readonly number[], g: readonly number[], f: number): { x: number[]; y: number[] } {
  return {
    x: g.map((v, i) => v * Math.cos(2 * Math.PI * f * t[i])),
    y: g.map((v, i) => -v * Math.sin(2 * Math.PI * f * t[i])),
  }
}

/**
 * The centre of mass of the wound-up graph at m winding frequencies f_k = k · step, k = 0 … m − 1: (1/N) Σ g(t_n)
 * e^{−2πi f_k t_n}, from one zoom FFT. Multiply by T = N / FS for the transform over [0, T).
 */
export function centreCurve(
  g: readonly number[],
  step: number,
  m: number,
): { f: number[]; re: number[]; im: number[] } {
  const z = zoomFft(g as number[], [0, step * m], m, FS)
  const n = g.length
  return {
    f: Array.from({ length: m }, (_, k) => k * step),
    re: toFlat(z.re).map((v) => v / n),
    im: toFlat(z.im).map((v) => v / n),
  }
}

/** The centre of mass at one winding frequency f, as [real, imaginary]. */
export function centreAt(g: readonly number[], f: number): [number, number] {
  const z = zoomFft(g as number[], [f, f + 1], 1, FS)
  return [toFlat(z.re)[0] / g.length, toFlat(z.im)[0] / g.length]
}

/**
 * Low-pass filtering by the transform: the DFT of the samples, its bins at or above `cutoff` set to zero, and the
 * inverse DFT. Returns the bin frequencies, |ĝ(f_k)| = |X_k| / FS (the transform over [0, T) at the bins), which bins
 * were kept, and the filtered signal.
 */
export function lowPass(
  g: readonly number[],
  cutoff: number,
): { f: number[]; magnitude: number[]; kept: boolean[]; filtered: number[] } {
  const n = g.length
  const spectrum = rfft(g as number[])
  const f = toFlat(rfftfreq(n, 1 / FS))
  const kept = f.map((v) => v < cutoff)
  const re = toFlat(spectrum.re).map((v, k) => (kept[k] ? v : 0))
  const im = toFlat(spectrum.im).map((v, k) => (kept[k] ? v : 0))
  return {
    f,
    magnitude: toFlat(absComplex(spectrum)).map((v) => v / FS),
    kept,
    filtered: toFlat(irfft({ re, im }, n)),
  }
}
