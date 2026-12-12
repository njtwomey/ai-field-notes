/** Test signals and time-frequency helpers shared by the time-frequency notes. */
import { fft, ifft, rfft } from 'omai-engine/numerics/fourier'
import { getWindow, hilbert, wignerVille as wvd } from 'omai-engine/signal'
import { absComplex, toFlat } from 'omai-engine/tensor'

/** Whether n is a positive power of two. */
export const isPowerOfTwo = (n: number) => Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0

const TAU = 2 * Math.PI

/**
 * The complex FFT of (re, im), written back into the two arrays. The inverse is unscaled (no 1/N), so callers divide
 * by N where they need the true inverse.
 */
export function fftParts(re: Float64Array, im: Float64Array, inverse = false): void {
  const out = inverse ? ifft({ re, im }, undefined, -1, 'forward') : fft({ re, im })
  re.set(toFlat(out.re))
  im.set(toFlat(out.im))
}

/** One-sided magnitude spectrum |X[k]|, k = 0 … nfft/2, of x zero-padded to nfft samples. */
export function magnitudeSpectrum(x: ArrayLike<number>, nfft = x.length): number[] {
  return toFlat(absComplex(rfft(Float64Array.from(x), nfft)))
}

/** Decibels, 20 log₁₀ of a magnitude, floored so that zeros stay finite. */
export const db = (magnitude: number, floor = -200) => Math.max(floor, 20 * Math.log10(Math.max(magnitude, 1e-300)))

/**
 * Magnitude spectrogram: Hann-windowed frames of `size` samples every `hop` samples, each zero-padded to `nfft`.
 * Returns each frame's one-sided magnitude spectrum and the frame's centre in samples.
 */
export function spectrogram(x: ArrayLike<number>, size: number, hop: number, nfft = size) {
  const w = toFlat(getWindow('hann', size))
  const frames: number[][] = []
  const centres: number[] = []
  for (let start = 0; start + size <= x.length; start += hop) {
    frames.push(
      magnitudeSpectrum(
        Float64Array.from(w, (wi, i) => x[start + i] * wi),
        nfft,
      ),
    )
    centres.push(start + size / 2)
  }
  return { frames, centres }
}

/** Linear chirp cos(2π(f0 t + (f1 − f0) t² / (2T))) over n samples at rate fs, sweeping f0 → f1 Hz. */
export function chirp(n: number, fs: number, f0: number, f1: number, amplitude = 1): Float64Array {
  const duration = n / fs
  const k = (f1 - f0) / duration
  const x = new Float64Array(n)
  for (let i = 0; i < n; i++) {
    const t = i / fs
    x[i] = amplitude * Math.cos(TAU * (f0 * t + 0.5 * k * t * t))
  }
  return x
}

/**
 * Analytic signal z = x + i H{x} by zeroing the negative-frequency half of the FFT (length a power of two). Returns
 * real and imaginary parts.
 */
export function analytic(x: ArrayLike<number>): { re: Float64Array; im: Float64Array } {
  const n = x.length
  if (!isPowerOfTwo(n)) throw new Error('analytic: length must be a power of two')
  const z = hilbert(Float64Array.from(x))
  return { re: Float64Array.from(toFlat(z.re)), im: Float64Array.from(toFlat(z.im)) }
}

/**
 * Discrete Wigner–Ville distribution of an analytic signal z (length N, a power of two):
 * W[n, k] = Σ_m z[n+m] z*[n−m] e^{−i2π k (2m) / (2N)}, for lags |m| < min(n+1, N−n, N/2).
 * Row n is time; column k covers frequencies k f_s / (2N), k = 0..N−1, i.e. 0 to just below f_s/2.
 */
export function wignerVille(z: { re: ArrayLike<number>; im: ArrayLike<number> }): Float64Array[] {
  const n = z.re.length
  // omai returns the distribution as [frequency, time]; the rows here are times.
  const values = toFlat(wvd({ re: Float64Array.from(z.re), im: Float64Array.from(z.im) }, { analytic: false }).values)
  return Array.from({ length: n }, (_, t) => Float64Array.from({ length: n }, (_, k) => values[k * n + t]))
}
