/** Audio feature helpers shared by the audio notes: mel filter banks, power spectrograms, the DCT, and synthesis. */
import { dct as trigDct, rfft } from 'omai-engine/numerics/fourier'
import { Generator, keyFromPath } from 'omai-engine/random'
import { audio, getWindow } from 'omai-engine/signal'
import { absComplex, toArray, toFlat } from 'omai-engine/tensor'

export type MelNorm = 'htk' | 'slaney'

/** The window names the audio notes use (scipy.signal.get_window names, plus 'rectangular' and 'triangular'). */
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

/**
 * Triangular mel filter bank: `count` filters with edges equally spaced in mel between fMin and fMax, evaluated at
 * the `nfft/2 + 1` bin frequencies. 'htk' filters peak at 1; 'slaney' filters are scaled to unit area in Hz (2 / band
 * width), so wide high-frequency filters do not dominate.
 */
export function melFilterBank(count: number, nfft: number, fs: number, fMin = 0, fMax = fs / 2, norm: MelNorm = 'htk') {
  // Edges on the HTK mel scale; librosa's filters with norm null (peak 1) or 'slaney' (2 / band width).
  const edges = toFlat(audio.melFrequencies(count + 2, fMin, fMax, true))
  const bins = toFlat(audio.fftFrequencies(fs, nfft))
  const filters = toArray(
    audio.melFilterBank(fs, nfft, {
      nMels: count,
      fmin: fMin,
      fmax: fMax,
      htk: true,
      norm: norm === 'slaney' ? 'slaney' : null,
    }),
  ) as number[][]
  return { filters, edges, bins }
}

/** |X[k]|, k = 0..nfft/2, of a real signal zero-padded (or cut) to nfft samples: the one-sided magnitude spectrum. */
export const magnitudeSpectrum = (x: ArrayLike<number>, nfft = nextPowerOfTwo(x.length)): number[] =>
  toFlat(absComplex(rfft(Array.from(x), nfft)))

/**
 * Short-time magnitude spectra: frames of `size` samples every `hop` samples (no padding), each multiplied by a
 * periodic window and transformed at nfft points. Returns frames × (nfft/2 + 1) magnitudes and the frame centres in
 * samples.
 */
export function stft(
  x: ArrayLike<number>,
  size: number,
  hop: number,
  window: WindowName = 'hann',
  nfft = nextPowerOfTwo(size),
) {
  const w = toFlat(getWindow(windowSpec(window), size))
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

/** Power spectrogram |STFT|²: frames × bins. */
export function powerSpectrogram(x: ArrayLike<number>, size: number, hop: number, nfft = size) {
  const { frames, centres } = stft(x, size, hop, 'hann', nfft)
  return { power: frames.map((f) => Array.from(f, (v) => v * v)), centres }
}

/** Apply a filter bank to each power frame: frames × filters. */
export const applyBank = (power: number[][], filters: number[][]) =>
  power.map((frame) => filters.map((w) => w.reduce((s, wk, k) => s + wk * frame[k], 0)))

/** Orthonormal DCT-II, as scipy.fft.dct(norm='ortho'). */
export const dct = (x: ArrayLike<number>): number[] => toFlat(trigDct(Array.from(x), 2, { norm: 'ortho' }))

/** A harmonic tone: Σ_h amp(h) cos(2π h f0 t), with optional white noise of standard deviation `noise`. */
export function harmonicTone(
  f0: number,
  fs: number,
  n: number,
  harmonics = 10,
  noise = 0,
  seed = 1,
  amp = (h: number) => 1 / h,
) {
  const z = toFlat(new Generator(keyFromPath(0, seed)).normal([n]))
  return Array.from({ length: n }, (_, i) => {
    let s = 0
    for (let h = 1; h <= harmonics && h * f0 < fs / 2; h++) s += amp(h) * Math.cos((2 * Math.PI * h * f0 * i) / fs)
    return s + noise * z[i]
  })
}

/** Linear chirp from f1 to f2 Hz over n samples. */
export const chirp = (f1: number, f2: number, fs: number, n: number) =>
  Array.from({ length: n }, (_, i) => {
    const t = i / fs
    const T = n / fs
    return Math.cos(2 * Math.PI * (f1 * t + ((f2 - f1) * t * t) / (2 * T)))
  })
