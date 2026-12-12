/**
 * Figure-specific signals and analyses of the signal-processing pages, composed from omai-engine calls: the four
 * Donoho–Johnstone test functions (blocks, bumps, HeaviSine, Doppler; Donoho and Johnstone 1994); a synthetic voiced
 * sound, a glottal pulse train at f₀ (optionally with vibrato) through formant resonators (Fant's source–filter model),
 * with its true f₀; the cepstral and YIN analyses of one frame that the pitch figure draws; the spectral Wiener
 * denoiser with a known noise variance; the reassigned spectrogram binned onto a time–frequency grid; a linear chirp;
 * and the sifts of empirical mode decomposition with their envelopes. Nothing here draws at random.
 */
import { correlate } from 'omai-engine/numerics/convolution'
import { rfft } from 'omai-engine/numerics/fourier'
import {
  cepstralPitch,
  emdAlgorithm,
  findPeaks,
  fixedSiftStop,
  getWindow,
  image,
  lfilter,
  lifter,
  nonCausalWiener,
  realCepstrum,
  type ReassignmentOptions,
  reassignedSpectrogram,
} from 'omai-engine/signal'
import { absComplex, cumsum, mul, toFlat } from 'omai-engine/tensor'
import { recorder, runAlgorithm, tensorSeries, tracePolicy } from 'omai-engine/trace'

/** The names of the Donoho–Johnstone test functions. */
export type TestFunctionName = 'blocks' | 'bumps' | 'heavisine' | 'doppler'

const BLOCK_T = [0.1, 0.13, 0.15, 0.23, 0.25, 0.4, 0.44, 0.65, 0.76, 0.78, 0.81]
const BLOCK_H = [4, -5, 3, -4, 5, -4.2, 2.1, 4.3, -3.1, 2.1, -4.2]
const BUMP_H = [4, 5, 3, 4, 5, 4.2, 2.1, 4.3, 3.1, 5.1, 4.2]
const BUMP_W = [0.005, 0.005, 0.006, 0.01, 0.01, 0.03, 0.01, 0.01, 0.005, 0.008, 0.005]

/**
 * A Donoho–Johnstone test function at t_i = i / n, i = 0 … n − 1, with the paper's constants, centred and scaled to
 * zero mean and unit (population) standard deviation, so noise of sd σ gives a power SNR of 1/σ².
 */
export function testFunction(name: TestFunctionName, n: number): number[] {
  const f = (t: number): number => {
    switch (name) {
      case 'blocks':
        return BLOCK_T.reduce((s, tj, j) => s + (BLOCK_H[j] ?? 0) * (t >= tj ? 1 : 0), 0)
      case 'bumps':
        return BLOCK_T.reduce((s, tj, j) => s + (BUMP_H[j] ?? 0) * (1 + Math.abs((t - tj) / (BUMP_W[j] ?? 1))) ** -4, 0)
      case 'heavisine':
        return 4 * Math.sin(4 * Math.PI * t) - Math.sign(t - 0.3) - Math.sign(0.72 - t)
      case 'doppler':
        return Math.sqrt(t * (1 - t)) * Math.sin((2.1 * Math.PI) / (t + 0.05))
    }
  }
  const v = Array.from({ length: n }, (_, i) => f(i / n))
  const mean = v.reduce((a, b) => a + b, 0) / n
  const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / n) || 1
  return v.map((u) => (u - mean) / sd)
}

/** One formant: a two-pole resonance at `frequency` Hz whose −3 dB bandwidth is `bandwidth` Hz. */
export type Formant = { frequency: number; bandwidth: number }

/** Options of {@link voicedSound}. */
export type VoicedOptions = {
  /** Sample rate in Hz (default 8000). */
  fs?: number
  /** Fundamental frequency in Hz (default 140). */
  f0?: number
  /** Vibrato f₀(t) = f₀ (1 + d sin 2πrt): depth d (a fraction of f₀) and rate r in Hz (default none). */
  vibrato?: { depth: number; rate: number }
  /** Formants (default an /a/: 730, 1090 and 2440 Hz, of bandwidths 90, 110 and 160 Hz). */
  formants?: readonly Formant[]
}

/**
 * A synthetic voiced sound: a unit pulse at every glottal closure (each sample where the phase ∫ f₀(t) dt crosses an
 * integer), smoothed by a one-pole glottal low-pass (pole at 0.95), then a cascade of two-pole resonators, one per
 * formant, with poles at r e^{±iθ}, r = e^{−πB/fs}, θ = 2πF/fs; each filter (omai-engine `lfilter`) has unit gain at
 * 0 Hz, and the output is scaled to a peak |x| of 1. Returns the samples and the true f₀ at each sample.
 */
export function voicedSound(n: number, options: VoicedOptions = {}): { x: number[]; f0: number[] } {
  const fs = options.fs ?? 8000
  const f0 = options.f0 ?? 140
  const formants = options.formants ?? [
    { frequency: 730, bandwidth: 90 },
    { frequency: 1090, bandwidth: 110 },
    { frequency: 2440, bandwidth: 160 },
  ]
  const pulses = new Array<number>(n).fill(0)
  const pitch = new Array<number>(n).fill(f0)
  let phase = 0
  for (let i = 0; i < n; i++) {
    const v = options.vibrato
    const p = v ? f0 * (1 + v.depth * Math.sin((2 * Math.PI * v.rate * i) / fs)) : f0
    pitch[i] = p
    const next = phase + p / fs
    if (Math.floor(next) > Math.floor(phase)) pulses[i] = 1
    phase = next
  }
  let y = lfilter([1 - 0.95], [1, -0.95], pulses)
  for (const { frequency, bandwidth } of formants) {
    const r = Math.exp((-Math.PI * bandwidth) / fs)
    const a1 = -2 * r * Math.cos((2 * Math.PI * frequency) / fs)
    const a2 = r * r
    y = lfilter([1 + a1 + a2], [1, a1, a2], y)
  }
  const values = toFlat(y)
  const peak = values.reduce((m, v) => Math.max(m, Math.abs(v)), 0) || 1
  return { x: values.map((v) => v / peak), f0: pitch }
}

/** The analyses of one voiced frame by the cepstrum: its log spectrum, liftered envelope, real cepstrum and pitch. */
export type CepstralFrame = {
  /** Frequencies (Hz) of the one-sided spectrum and the envelope. */
  f: number[]
  /** 20 log₁₀ |X| of the Hann-windowed frame. */
  db: number[]
  /** The envelope from the real cepstrum liftered below `lifter` samples, in dB. */
  envelopeDb: number[]
  /** Quefrencies (s) and the real cepstrum there, over the first half of the frame. */
  q: number[]
  cepstrum: number[]
  /** omai-engine `cepstralPitch` (the largest cepstral peak in [fs/fmax, fs/fmin], at a whole-sample quefrency). */
  f0: number
  quefrency: number
  peak: number
}

/**
 * The cepstral analysis of a frame under a symmetric Hann window: the log spectrum (`rfft`), the envelope
 * (`realCepstrum`, `lifter` low, then the real part of the `rfft` of the liftered cepstrum: natural log to dB), and
 * the pitch from the cepstral peak (`cepstralPitch`).
 */
export function cepstralFrame(
  x: readonly number[],
  options: { fs: number; lifter: number; fmin: number; fmax: number },
): CepstralFrame {
  const n = x.length
  const frame = toFlat(mul([...x], getWindow('hann', n, false)))
  const fs = options.fs
  const half = Math.floor(n / 2)
  const mag = toFlat(absComplex(rfft(frame)))
  const c = toFlat(realCepstrum(frame))
  const env = toFlat(rfft(lifter(c, options.lifter, 'low')).re)
  const f0 = cepstralPitch(frame, fs, { fmin: options.fmin, fmax: options.fmax })
  const q = Math.round(fs / f0)
  return {
    f: mag.map((_, k) => (k * fs) / n),
    db: mag.map((v) => 20 * Math.log10(Math.max(v, 1e-12))),
    envelopeDb: env.map((v) => (20 * v) / Math.LN10),
    q: Array.from({ length: half }, (_, k) => k / fs),
    cepstrum: c.slice(0, half),
    f0,
    quefrency: q / fs,
    peak: c[q] ?? Number.NaN,
  }
}

/** YIN on one frame: the cumulative-mean-normalised difference d′(τ) over its lags and the first dip below threshold. */
export type YinFrame = {
  /** Lags (s) and d′ there, for τ = 0 … ⌈fs/fmin⌉. */
  lags: number[]
  dPrime: number[]
  f0: number
  period: number
  /** d′ at the chosen lag. */
  aperiodicity: number
  /** Whether some d′ fell below the threshold (otherwise the global minimum is taken). */
  voiced: boolean
}

/** The parabola's vertex offset through three equally spaced samples, clamped to half a sample. */
function vertex(a: number, b: number, c: number): number {
  const den = a - 2 * b + c
  if (!(Math.abs(den) > 0) || !Number.isFinite(den)) return 0
  return Math.max(-0.5, Math.min(0.5, (0.5 * (a - c)) / den))
}

/**
 * YIN (de Cheveigné and Kawahara 2002) on one frame, step by step: the difference d(τ) = Σ_{j<W} (x_j − x_{j+τ})² over a
 * fixed window W = n − τ_max − 1, as e₀ + e_τ − 2 r(τ) with r from omai-engine `correlate` and the energies from
 * `cumsum`; d′(τ) = d(τ) τ / Σ_{j ≤ τ} d(j); the first τ in [fs/fmax, fs/fmin] with d′ below the threshold, followed
 * down to its local minimum (else the global minimum, unvoiced), refined by a parabola.
 */
export function yinFrame(
  x: readonly number[],
  options: { fs: number; fmin: number; fmax: number; threshold: number },
): YinFrame {
  const { fs, threshold } = options
  const n = x.length
  const tauMax = Math.ceil(fs / options.fmin)
  const tauMin = Math.max(2, Math.floor(fs / options.fmax))
  const maxLag = tauMax + 1
  const w = n - maxLag
  const r = toFlat(correlate([...x], x.slice(0, w), 'valid'))
  const energy = toFlat(cumsum(x.map((v) => v * v)))
  const sum = (a: number, b: number) => (energy[b - 1] ?? 0) - (a > 0 ? (energy[a - 1] ?? 0) : 0)
  const dp = [1]
  let running = 0
  for (let tau = 1; tau <= maxLag; tau++) {
    const d = sum(0, w) + sum(tau, tau + w) - 2 * (r[tau] ?? 0)
    running += d
    dp.push(running > 0 ? (d * tau) / running : 1)
  }
  const at = (t: number) => dp[t] ?? Number.POSITIVE_INFINITY
  let tau = -1
  for (let t = tauMin; t <= tauMax; t++)
    if (at(t) < threshold) {
      while (t + 1 <= tauMax && at(t + 1) < at(t)) t++
      tau = t
      break
    }
  const voiced = tau >= 0
  if (!voiced) {
    tau = tauMin
    for (let t = tauMin; t <= tauMax; t++) if (at(t) < at(tau)) tau = t
  }
  const period = (tau + vertex(at(tau - 1), at(tau), at(tau + 1))) / fs
  return {
    lags: dp.slice(0, tauMax + 1).map((_, k) => k / fs),
    dPrime: dp.slice(0, tauMax + 1),
    f0: 1 / period,
    period,
    aperiodicity: at(tau),
    voiced,
  }
}

/**
 * The spectral (non-causal) Wiener filter with a known white-noise variance σ²: the noise power n σ² at every bin of
 * the record's DFT, the signal power by subtraction from the noisy periodogram smoothed over `smoothing` bins
 * (circularly), and omai-engine `nonCausalWiener`, whose gain S/(S + N) is then max(0, 1 − nσ²/P̃).
 */
export function spectralWiener(y: readonly number[], variance: number, smoothing = 9): number[] {
  const n = y.length
  const X = rfft([...y])
  const re = toFlat(X.re)
  const im = toFlat(X.im)
  const half = re.map((v, k) => v * v + (im[k] ?? 0) ** 2)
  // The two-sided periodogram, smoothed with wrap-around, read back at the one-sided bins.
  const full = Array.from({ length: n }, (_, k) => half[k <= n / 2 ? k : n - k] ?? 0)
  const smooth = toFlat(image.uniformFilter1d(full, smoothing, -1, { mode: 'wrap' })).slice(0, half.length)
  const noise = n * variance
  return toFlat(
    nonCausalWiener(
      [...y],
      smooth.map((p) => Math.max(p - noise, 0)),
      noise,
    ),
  )
}

/**
 * The reassigned spectrogram on a grid: omai-engine `reassignedSpectrogram` moves each STFT value to its instantaneous
 * frequency and group delay; here each moved value's power |S|² is added to the nearest cell of a grid of `times` (s)
 * by `bins` frequencies from 0 to sr/2. Rows are frequencies, as a spectrogram's.
 */
export function reassignedGrid(
  y: readonly number[],
  options: ReassignmentOptions & { readonly sr: number },
  grid: { times: readonly number[]; bins: number },
): { t: number[]; f: number[]; z: number[][] } {
  const r = reassignedSpectrogram([...y], options)
  const f = toFlat(r.frequencies)
  const tt = toFlat(r.times)
  const m = toFlat(r.magnitudes)
  const { times, bins } = grid
  const t0 = times[0] ?? 0
  const dt = (times[1] ?? t0 + 1) - t0
  const df = options.sr / 2 / (bins - 1)
  const z = Array.from({ length: bins }, () => new Array<number>(times.length).fill(0))
  m.forEach((v, i) => {
    const fi = f[i]
    const ti = tt[i]
    if (fi === undefined || ti === undefined || !Number.isFinite(fi) || !Number.isFinite(ti)) return
    const row = Math.round(fi / df)
    const col = Math.round((ti - t0) / dt)
    const line = z[row]
    if (line === undefined || col < 0 || col >= times.length) return
    line[col] = (line[col] ?? 0) + v * v
  })
  return { t: [...times], f: Array.from({ length: bins }, (_, k) => k * df), z }
}

/**
 * A linear chirp cos(2π(f₀t + ½(f₁ − f₀)t²/t₁)) at the times `t` (scipy.signal.chirp, method 'linear'): its
 * instantaneous frequency runs from f₀ at t = 0 to f₁ at t = t₁.
 */
export function linearChirp(t: readonly number[], f0: number, t1: number, f1: number): number[] {
  return t.map((s) => Math.cos(2 * Math.PI * (f0 * s + (0.5 * (f1 - f0) * s * s) / t1)))
}

/** One frame of a sift walk-through: the candidate, and for k ≥ 1 the sift that produced it. */
export type SiftFrame = {
  /** The candidate after k sifts (the signal at k = 0). */
  h: number[]
  /** The candidate the k-th sift started from, its upper and lower envelopes and their mean (empty at k = 0). */
  before: number[]
  upper: number[]
  lower: number[]
  mean: number[]
  /** The local maxima and minima of the curve the envelopes run through (of the signal at k = 0). */
  maxima: number
  minima: number
}

/**
 * The first `sifts` sifts of empirical mode decomposition (omai-engine `emdAlgorithm` with `fixedSiftStop`, one
 * mode), frame by frame: the candidate after each sift is the 'emd/imf' trace of that step and the two envelopes the
 * 'emd/envelope' trace (upper then lower), read back from a recorder at full detail. Extrema are counted with
 * omai-engine `findPeaks` on the candidate and its negation.
 */
export function siftTrace(x: readonly number[], sifts: number): SiftFrame[] {
  const rec = recorder()
  runAlgorithm(emdAlgorithm([...x], { stopping: fixedSiftStop(sifts), maxImfs: 1 }), {
    maxSteps: sifts,
    tracer: rec,
    policy: tracePolicy({ tensors: true, roles: ['state', 'output'], detail: 'full', maxTensorSize: 4 * x.length }),
  })
  const run = rec.run()
  const byStep = (name: string) => new Map(tensorSeries(run, name).map((e) => [e.step, [...(e.values ?? [])]]))
  const candidates = byStep('emd/imf')
  const envelopes = byStep('emd/envelope')
  const n = x.length
  const count = (h: readonly number[]) => ({
    maxima: findPeaks([...h]).peaks.length,
    minima: findPeaks(h.map((v) => -v)).peaks.length,
  })
  const frames: SiftFrame[] = [{ h: [...x], before: [], upper: [], lower: [], mean: [], ...count(x) }]
  for (let k = 1; k <= sifts; k++) {
    const h = candidates.get(k - 1)
    const e = envelopes.get(k - 1)
    const prev = frames[k - 1]
    if (h === undefined || e === undefined || prev === undefined) break
    const upper = e.slice(0, n)
    const lower = e.slice(n, 2 * n)
    frames.push({
      h,
      before: prev.h,
      upper,
      lower,
      mean: upper.map((u, i) => 0.5 * (u + (lower[i] ?? 0))),
      ...count(prev.h),
    })
  }
  return frames
}
