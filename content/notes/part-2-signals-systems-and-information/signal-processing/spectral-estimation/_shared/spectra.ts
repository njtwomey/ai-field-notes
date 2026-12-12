/**
 * Spectral-estimation helpers for the spectral-estimation notes. A power spectral density here is the two-sided
 * S(ω) = Σ_m r[m] e^{−iωm} of a real, unit-spaced signal, evaluated for ω ∈ [0, π]; unit-variance white noise has
 * S(ω) = 1. The DFT, windows, tapers, AR filtering and fits, and eigendecompositions come from omai.
 */
import { eigh } from 'omai-engine/numerics/linalg'
import { rfft } from 'omai-engine/numerics/fourier'
import { Generator, keyFromPath } from 'omai-engine/random'
import {
  burg as omaiBurg,
  dpss as slepian,
  getWindow,
  levinsonDurbin as omaiLevinson,
  lfilter,
} from 'omai-engine/signal'
import { freqz } from 'omai-engine/systems'
import { autocovariance as acovf } from 'omai-engine/timeseries'
import { absComplex, toArray, toFlat } from 'omai-engine/tensor'

/** The window names these notes use (scipy.signal.get_window names, plus 'rectangular' and 'triangular'). */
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

const windowSpec = (name: WindowName) => (name === 'rectangular' ? 'boxcar' : name === 'triangular' ? 'triang' : name)

/** The smallest power of two at least n (the default FFT length). */
const nextPowerOfTwo = (n: number) => 2 ** Math.max(0, Math.ceil(Math.log2(n)))

/** A periodic window of n samples, as plain numbers. */
export const windowOf = (win: WindowName, n: number): number[] => toFlat(getWindow(windowSpec(win), n))

/** Real and imaginary parts of X[k], k = 0..nfft/2, of a real signal zero-padded (or cut) to nfft samples. */
export function halfSpectrum(x: number[], nfft: number) {
  const z = rfft(Float64Array.from(x), nfft)
  return { re: toFlat(z.re), im: toFlat(z.im) }
}

/** Standard-normal white noise of length n. */
export function whiteNoise(n: number, seed: number): number[] {
  return toFlat(new Generator(keyFromPath(0, seed)).normal([n]))
}

/** An AR(p) process x[n] = Σ a_k x[n−k] + e[n], driven by unit-variance white noise, with a burn-in discarded. */
export function arProcess(a: number[], n: number, seed: number, burn = 500): number[] {
  // All-pole filter 1 / (1 − Σ a_k z^{−k}) from rest.
  const x = toFlat(lfilter([1], [1, ...a.map((ak) => -ak)], whiteNoise(n + burn, seed)))
  return x.slice(burn)
}

/** The true PSD of an AR(p) process with driving variance σ²: σ² / |1 − Σ a_k e^{−iωk}|², at the given ω. */
export function arSpectrum(a: number[], sigma2: number, omega: number[]): number[] {
  const { h } = freqz([1], [1, ...a.map((ak) => -ak)], omega)
  return toFlat(absComplex(h)).map((m) => sigma2 * m * m)
}

/**
 * Windowed periodogram of x: Ŝ(ω_k) = |Σ w[n] x[n] e^{−iω_k n}|² / Σ w[n]², at ω_k = 2πk/nfft for k = 0..nfft/2. With
 * a rectangular window this is the classical periodogram |X(e^{iω})|²/N, an estimate of the two-sided PSD S(ω), whose
 * integral over [−π, π) divided by 2π is the variance.
 */
export function periodogram(x: number[], win: WindowName = 'rectangular', nfft = nextPowerOfTwo(x.length)) {
  const w = windowOf(win, x.length)
  const u = w.reduce((s, v) => s + v * v, 0)
  const { re, im } = halfSpectrum(
    x.map((v, i) => v * w[i]),
    nfft,
  )
  const half = nfft / 2 + 1
  const omega = Array.from({ length: half }, (_, k) => (2 * Math.PI * k) / nfft)
  const psd = Array.from({ length: half }, (_, k) => (re[k] * re[k] + im[k] * im[k]) / u)
  return { omega, psd }
}

/** Welch's estimate: average of windowed periodograms of segments of length `seg`, stepping by `seg − overlap`. */
export function welch(x: number[], seg: number, overlap: number, win: WindowName = 'hann') {
  const step = Math.max(1, seg - overlap)
  let sum: number[] | null = null
  let omega: number[] = []
  let count = 0
  for (let start = 0; start + seg <= x.length; start += step) {
    const p = periodogram(x.slice(start, start + seg), win, seg)
    omega = p.omega
    sum = sum ? sum.map((v, i) => v + p.psd[i]) : [...p.psd]
    count++
  }
  return { omega, psd: (sum ?? []).map((v) => v / count), segments: count }
}

/** Sample autocovariance r̂[m] = (1/N) Σ_{n} (x[n] − x̄)(x[n+m] − x̄) for m = 0..maxLag (the biased estimator). */
export function autocovariance(x: number[], maxLag: number): number[] {
  return Array.from(acovf(x, maxLag))
}

/**
 * Levinson–Durbin recursion: solves the Yule–Walker equations for AR coefficients a_1..a_p from autocovariances
 * r[0..p], returning the coefficients, the driving variance and the reflection coefficients.
 */
export function levinsonDurbin(r: number[], p: number) {
  const model = omaiLevinson(r.slice(0, p + 1))
  return { a: toFlat(model.ar), sigma2: toFlat(model.sigma2)[0], reflection: toFlat(model.reflection) }
}

/**
 * Burg's method: reflection coefficients from forward and backward prediction errors, then the AR coefficients. The
 * driving variance is the mean square Σ x² / N reduced by (1 − κ_m²) at each order (omai's own sigma2 follows
 * statsmodels and divides by 2(N − p) instead).
 */
export function burg(x: number[], p: number) {
  const model = omaiBurg(x, p, false)
  const reflection = toFlat(model.reflection)
  const sigma2 = reflection.reduce(
    (err, kappa) => err * (1 - kappa * kappa),
    x.reduce((s, v) => s + v * v, 0) / x.length,
  )
  return { a: toFlat(model.ar), sigma2 }
}

/**
 * Eigenvalues and eigenvectors of a real symmetric matrix. Returns them sorted by decreasing eigenvalue; vectors[k] is
 * the unit eigenvector for values[k].
 */
export function symmetricEigen(input: number[][]): { values: number[]; vectors: number[][] } {
  const { eigenvalues, eigenvectors } = eigh(input)
  // omai sorts ascending with eigenvectors as columns.
  const values = toFlat(eigenvalues)
  const columns = toArray(eigenvectors) as number[][]
  const order = values.map((_, i) => values.length - 1 - i)
  return { values: order.map((i) => values[i]), vectors: order.map((i) => columns.map((row) => row[i])) }
}

/**
 * The first k discrete prolate spheroidal sequences (Slepian tapers) of length n and half-bandwidth W = NW/n, the
 * leading eigenvectors of the tridiagonal matrix that commutes with the concentration operator (omai's dpss). Each has unit energy
 * and a positive sum (odd-order tapers have a positive leading slope).
 */
const dpssCache = new Map<string, number[][]>()

export function dpss(n: number, nw: number, k: number): number[][] {
  // The tapers depend only on N and NW, and the eigenproblem is the expensive part, so it is computed once per pair.
  const key = `${n}:${nw}`
  const cached = dpssCache.get(key)
  if (cached && cached.length >= k) return cached.slice(0, k)
  const all = computeDpss(n, nw, Math.max(k, Math.floor(2 * nw)))
  dpssCache.set(key, all)
  return all.slice(0, k)
}

function computeDpss(n: number, nw: number, k: number): number[][] {
  // Unit-energy tapers with SciPy's sign convention: even tapers sum positively, odd tapers start positively.
  return toArray(slepian(n, nw, { kmax: k, norm: 2 })) as number[][]
}

/** Thomson's multitaper estimate: the average of the k eigenspectra |Σ v_k[n] x[n] e^{−iωn}|². */
export function multitaper(x: number[], nw: number, k: number, nfft = nextPowerOfTwo(x.length)) {
  const tapers = dpss(x.length, nw, k)
  const half = nfft / 2 + 1
  const sum = new Array<number>(half).fill(0)
  for (const v of tapers) {
    const { re, im } = halfSpectrum(
      x.map((val, i) => val * v[i]),
      nfft,
    )
    for (let j = 0; j < half; j++) sum[j] += re[j] * re[j] + im[j] * im[j]
  }
  const omega = Array.from({ length: half }, (_, j) => (2 * Math.PI * j) / nfft)
  return { omega, psd: sum.map((s) => s / k), tapers }
}

/** Decibels of a power, 10 log₁₀, floored. */
export const powerDb = (p: number, floor = -120) => Math.max(floor, 10 * Math.log10(Math.max(p, 1e-30)))
