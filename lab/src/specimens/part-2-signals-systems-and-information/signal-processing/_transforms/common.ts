/**
 * Small helpers shared by the filters-and-transforms pages: stems for discrete sequences, one-sided DFT amplitude
 * spectra, SNR, seeded noise and raster rows. Signal processing itself comes from omai-engine; these only shape its
 * results for the charts.
 */
import { rfft } from 'omai-engine/numerics/fourier'
import { keyFromPath, normal } from 'omai-engine/random'
import { getWindow, type WindowSpec } from 'omai-engine/signal'
import { imag, real, toFlat, type Value } from 'omai-engine/tensor'

/**
 * A stem plot's stalks from (xᵢ, base) to (xᵢ, yᵢ) as one NaN-broken curve for `lines` (draw `points` for the heads):
 * `lines([{ ...stems(x, y), colour: t.muted, width: 1 }])`.
 */
export function stems(x: ArrayLike<number>, y: ArrayLike<number>, base = 0): { x: number[]; y: number[] } {
  const xs: number[] = []
  const ys: number[] = []
  for (let i = 0; i < x.length; i++) {
    const xi = x[i] ?? 0
    xs.push(xi, xi, Number.NaN)
    ys.push(base, y[i] ?? 0, Number.NaN)
  }
  return { x: xs, y: ys }
}

/**
 * The one-sided amplitude spectrum of x under a window, scaled so that a sinusoid A cos(2πfn + φ) centred on a bin reads
 * A at that bin (2|X_k| / Σw; DC and Nyquist once), at nfft = pad·N points; with its phase in radians, frequencies in
 * cycles per sample, and the raw bins X.
 */
export function amplitudeSpectrum(x: ArrayLike<number>, window: WindowSpec = 'rectangular', pad = 1) {
  const n = x.length
  const w = toFlat(getWindow(window, n))
  const gain = w.reduce((a, b) => a + b, 0)
  const nfft = n * pad
  const spectrum = rfft(
    Float64Array.from({ length: n }, (_, i) => (x[i] ?? 0) * (w[i] ?? 0)),
    nfft,
  )
  const re = toFlat(real(spectrum))
  const im = toFlat(imag(spectrum))
  const X = re.map((r, k) => ({ re: r, im: im[k] ?? 0 }))
  const f = X.map((_, k) => k / nfft)
  const amp = X.map((z, k) => ((k === 0 || 2 * k === nfft ? 1 : 2) * Math.hypot(z.re, z.im)) / gain)
  const phase = X.map((z) => Math.atan2(z.im, z.re))
  return { f, amp, phase, X }
}

/** 10 log₁₀ of signal power over error power, in dB. */
export function snrDb(clean: ArrayLike<number>, estimate: ArrayLike<number>): number {
  let s = 0
  let e = 0
  for (let i = 0; i < clean.length; i++) {
    const c = clean[i] ?? 0
    s += c ** 2
    e += (c - (estimate[i] ?? 0)) ** 2
  }
  return 10 * Math.log10(s / Math.max(e, 1e-300))
}

/** n seeded standard-normal draws times sd (the same draws for the same name). */
export function noise(name: string, n: number, sd = 1): number[] {
  if (n <= 0) return []
  return toFlat(normal(keyFromPath(0, name), [n])).map((v) => sd * v)
}

/** The rows of a [r, c] tensor, for a heatmap. */
export function rows(t: Value): number[][] {
  const [r = 0, c = 0] = t.shape
  const v = toFlat(t)
  return Array.from({ length: r }, (_, i) => v.slice(i * c, (i + 1) * c))
}

/** Decibels 20 log₁₀ |v| floored at `floor` dB. */
export const db = (v: number, floor = -120) => Math.max(floor, 20 * Math.log10(Math.max(Math.abs(v), 1e-300)))

/** 0, 1, …, n − 1. */
export const range = (n: number) => Array.from({ length: n }, (_, i) => i)

/** Fixed number formatting for readouts. */
export const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? v.toFixed(digits) : '—')
