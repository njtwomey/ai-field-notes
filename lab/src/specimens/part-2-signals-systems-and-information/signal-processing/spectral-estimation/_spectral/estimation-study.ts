/**
 * The spectral-estimation study behind the specimen, composed from omai-engine: one realisation of the chosen process
 * (an AR(2) with a draggable pole pair, Percival and Walden's AR(4), or two sinusoids in white noise) with its true
 * spectrum; the chosen estimate (periodogram, Welch, Bartlett, Blackman–Tukey, multitaper, AR by Burg, Yule–Walker or
 * least squares, MUSIC) with its equivalent degrees of freedom; the dB error against the truth; and the bias–variance
 * sweep of the estimator's smoothing knob over replicate realisations.
 */
import { arx } from 'omai-engine/dynamics'
import { polyroots } from 'omai-engine/numerics/polynomial'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import {
  arSpectrum,
  bartlettSpectrum,
  blackmanTukey,
  burg,
  esprit,
  getWindow,
  multitaper,
  music,
  periodogram,
  type Spectrum,
  spectralConfidenceInterval,
  welch,
  welchDof,
  yuleWalker,
} from 'omai-engine/signal'
import { imag, real, toFlat } from 'omai-engine/tensor'
import { arPsdAt, arSeries, poleCoefficients } from './spectral-data'

const TAU = 2 * Math.PI

/** Percival and Walden's AR(4) (1993, eq. 46a): two pairs of poles near the unit circle, a 65 dB dynamic range. */
export const PW_AR4 = [2.7607, -3.8106, 2.6535, -0.9238]
export const REPLICATES = 12

export type WindowName = 'boxcar' | 'hann' | 'hamming' | 'blackman' | 'blackmanharris'
export type LagWindow = 'bartlett' | 'hann' | 'boxcar'
export type ArFit = 'burg' | 'yule-walker' | 'least-squares'

export type Process =
  | { readonly key: 'ar2'; readonly re: number; readonly im: number }
  | { readonly key: 'ar4' }
  | { readonly key: 'tones'; readonly f1: number; readonly gap: number; readonly level: number; readonly noise: number }

export type Estimator =
  | { readonly key: 'periodogram'; readonly window: WindowName }
  | { readonly key: 'welch'; readonly nperseg: number; readonly overlap: number; readonly window: WindowName }
  | { readonly key: 'bartlett'; readonly nperseg: number }
  | { readonly key: 'blackmanTukey'; readonly maxLag: number; readonly lagWindow: LagWindow }
  | { readonly key: 'multitaper'; readonly nw: number; readonly tapers: number; readonly adaptive: boolean }
  | { readonly key: 'burg'; readonly order: number; readonly method: ArFit }
  | { readonly key: 'music'; readonly sinusoids: number; readonly order: number }

export const WINDOW_NAMES: readonly WindowName[] = ['boxcar', 'hann', 'hamming', 'blackman', 'blackmanharris']
export const SEGMENT_LENGTHS = [16, 32, 64, 128, 256, 512, 1024]
const LAGS = [4, 8, 16, 32, 64, 128, 256]
const NWS = [1, 1.5, 2, 3, 4, 6, 8]
const ORDERS = [1, 2, 4, 8, 16, 32]

/** The pole of the AR(2) case, held inside radius 0.99 so the process stays stationary. */
export function pole(re: number, im: number) {
  const r = Math.hypot(re, im)
  const scale = r > 0.99 ? 0.99 / r : 1
  return { radius: r * scale, frequency: Math.atan2(im, re) / TAU }
}

/** The process's truth: its AR part, innovation variance, spectral lines and one-sided PSD at fs = 1. */
export function truthOf(p: Process) {
  const ar =
    p.key === 'ar2'
      ? (() => {
          const q = pole(p.re, p.im)
          return poleCoefficients(q.radius, q.frequency)
        })()
      : p.key === 'ar4'
        ? PW_AR4
        : []
  const sigma2 = p.key === 'tones' ? p.noise * p.noise : 1
  const lines =
    p.key === 'tones'
      ? [
          { frequency: p.f1, amplitude: 1 },
          { frequency: p.f1 + p.gap, amplitude: 10 ** (p.level / 20) },
        ]
      : []
  return { ar, sigma2, lines, psd: (f: readonly number[]) => arPsdAt(ar, sigma2, f) }
}

/** One seeded realisation of n samples of the process. */
export function draw(p: Process, n: number, seed: string): number[] {
  const name = `spectral-estimation-${seed}`
  const truth = truthOf(p)
  if (p.key !== 'tones') return arSeries(name, truth.ar, n)
  const phases = toFlat(uniform(keyFromPath(0, name, 'phases'), [truth.lines.length]))
  const eps = toFlat(normal(keyFromPath(0, name, 'noise'), [n]))
  return eps.map(
    (e, t) =>
      p.noise * e +
      truth.lines.reduce((s, l, k) => s + l.amplitude * Math.sin(TAU * l.frequency * t + TAU * (phases[k] ?? 0)), 0),
  )
}

export interface Estimate {
  readonly f: number[]
  readonly values: number[]
  /** Equivalent degrees of freedom (none for parametric estimates). */
  readonly dof?: number
  readonly note: string
  readonly lineFreqs?: number[]
}

const flat = (s: Spectrum) => ({ f: toFlat(s.frequencies), values: toFlat(s.values) })
const mean = (v: readonly number[]) => v.reduce((a, b) => a + b, 0) / Math.max(v.length, 1)

/** An AR(p) fit by Burg, Yule–Walker or ordinary least squares (omai's arx with no input) and its spectrum. */
function arFit(x: readonly number[], order: number, method: ArFit, nfft: number): Spectrum {
  const n = Math.floor(nfft / 2) + 1
  if (method === 'burg') return arSpectrum(burg(x, order), { n })
  if (method === 'yule-walker') return arSpectrum(yuleWalker(x, order, { method: 'mle' }), { n })
  const m = mean(x)
  const fit = arx(
    x.map((v) => v - m),
    new Array<number>(x.length).fill(0),
    { na: order, nb: 0 },
  )
  return arSpectrum({ ar: fit.a.map((v) => -v), sigma2: fit.noiseVariance }, { n })
}

/** The estimate on cycles per sample, with its equivalent degrees of freedom. */
export function estimate(e: Estimator, x: readonly number[]): Estimate {
  const n = x.length
  switch (e.key) {
    case 'periodogram':
      return { ...flat(periodogram(x, { window: e.window })), dof: 2, note: `bin 1/n = ${(1 / n).toFixed(4)}` }
    case 'welch': {
      const L = Math.min(e.nperseg, n)
      const noverlap = Math.floor((L * e.overlap) / 100)
      const segments = Math.max(1, Math.floor((n - noverlap) / (L - noverlap)))
      return {
        ...flat(welch(x, { nperseg: L, noverlap, window: e.window })),
        dof: welchDof(n, L, noverlap, e.window),
        note: `${segments} segments, bin 1/L = ${(1 / L).toFixed(4)}`,
      }
    }
    case 'bartlett': {
      const L = Math.min(e.nperseg, n)
      const segments = Math.max(1, Math.floor(n / L))
      return {
        ...flat(bartlettSpectrum(x, L)),
        dof: 2 * segments,
        note: `${segments} segments, bin 1/L = ${(1 / L).toFixed(4)}`,
      }
    }
    case 'blackmanTukey': {
      const M = Math.min(e.maxLag, n - 1)
      // ν = 2n / Σ w(m)² over the lags −M … M of the lag window.
      const w = toFlat(getWindow(e.lagWindow, 2 * M + 1, false))
      return {
        ...flat(blackmanTukey(x, { maxLag: M, window: e.lagWindow })),
        dof: (2 * n) / w.reduce((a, v) => a + v * v, 0),
        note: `resolution ≈ 1/M = ${(1 / M).toFixed(4)}`,
      }
    }
    case 'multitaper': {
      const k = Math.max(1, Math.min(e.tapers, Math.floor(2 * e.nw)))
      return {
        ...flat(multitaper(x, { nw: e.nw, k, adaptive: e.adaptive })),
        dof: 2 * k,
        note: `${k} tapers, bandwidth 2NW/n = ${((2 * e.nw) / n).toFixed(4)}`,
      }
    }
    case 'burg':
      return { ...flat(arFit(x, e.order, e.method, Math.max(512, n))), note: `AR(${e.order}) by ${e.method}` }
    case 'music': {
      // K real sinusoids are 2K complex exponentials.
      const m = Math.min(e.order, Math.floor(n / 2))
      const r = music(x, 2 * e.sinusoids, { m, nfft: Math.max(512, n) })
      return {
        ...flat(r.spectrum),
        note: `correlation matrix ${m} × ${m}`,
        lineFreqs: [...r.frequencies].sort((a, b) => a - b),
      }
    }
  }
}

/** The 95% χ² band of an estimate with ν degrees of freedom. */
export function band(values: readonly number[], dof: number) {
  const ci = spectralConfidenceInterval([...values], dof)
  return { lower: toFlat(ci.lower), upper: toFlat(ci.upper) }
}

const inBand = (f: number, exclude: readonly (readonly [number, number])[]) =>
  f >= 0.005 && f <= 0.495 && !exclude.some(([a, b]) => f >= a && f <= b)

/** The dB error of an estimate against the truth over (0.005, 0.495), lines excluded: mean, sd and rms. */
export function logSpectralError(
  f: readonly number[],
  est: readonly number[],
  truth: readonly number[],
  exclude: readonly (readonly [number, number])[],
) {
  const d: number[] = []
  f.forEach((fi, i) => {
    const e = est[i] ?? 0
    const t = truth[i] ?? 0
    if (e > 0 && t > 0 && inBand(fi, exclude)) d.push(10 * Math.log10(e / t))
  })
  if (d.length === 0) return { bias: Number.NaN, sd: Number.NaN, distance: Number.NaN }
  const bias = mean(d)
  const ms = mean(d.map((v) => v * v))
  return { bias, sd: Math.sqrt(Math.max(0, ms - bias * bias)), distance: Math.sqrt(ms) }
}

/** Squared bias and variance (dB²) of replicate estimates against the truth, averaged over the counted bins. */
function replicateError(
  f: readonly number[],
  estimates: readonly (readonly number[])[],
  truth: readonly number[],
  exclude: readonly (readonly [number, number])[],
) {
  let bias2 = 0
  let variance = 0
  let count = 0
  f.forEach((fi, i) => {
    const t = truth[i] ?? 0
    if (!(t > 0) || !inBand(fi, exclude)) return
    const d = estimates.map((e) => 10 * Math.log10(Math.max(e[i] ?? 0, 1e-300)))
    const m = mean(d)
    bias2 += (m - 10 * Math.log10(t)) ** 2
    variance += mean(d.map((v) => (v - m) ** 2))
    count++
  })
  return count === 0
    ? { bias2: Number.NaN, variance: Number.NaN }
    : { bias2: bias2 / count, variance: variance / count }
}

/** The dip (dB) between two peaks at f₁ and f₂, and whether it is at least 3 dB (the tones are resolved). */
export function peakDip(f: readonly number[], values: readonly number[], f1: number, f2: number) {
  const [lo, hi] = f1 < f2 ? [f1, f2] : [f2, f1]
  const q = (hi - lo) / 4
  let p1 = Number.NEGATIVE_INFINITY
  let p2 = Number.NEGATIVE_INFINITY
  let valley = Number.POSITIVE_INFINITY
  f.forEach((fi, i) => {
    const d = 10 * Math.log10(Math.max(values[i] ?? 0, 1e-300))
    if (Math.abs(fi - lo) <= q) p1 = Math.max(p1, d)
    if (Math.abs(fi - hi) <= q) p2 = Math.max(p2, d)
    if (fi > lo && fi < hi) valley = Math.min(valley, d)
  })
  if (!Number.isFinite(p1) || !Number.isFinite(p2) || !Number.isFinite(valley)) return { dip: 0, resolved: false }
  const dip = Math.min(p1, p2) - valley
  return { dip, resolved: dip >= 3 }
}

/** ESPRIT's frequencies of the two tones (K = 2 real sinusoids, 4 complex exponentials). */
export function espritTones(x: readonly number[]): number[] | null {
  try {
    return [...esprit(x, 4, { m: Math.min(40, Math.floor(x.length / 3)) })].sort((a, b) => a - b)
  } catch {
    return null
  }
}

/** The poles of the process: the roots of z^p − Σφᵢz^{p−i}, or for sinusoids the points e^{±2πifₖ}. */
export function polesOf(p: Process) {
  const truth = truthOf(p)
  if (truth.ar.length > 0) {
    const r = polyroots([...[...truth.ar].reverse().map((v) => -v), 1])
    return { x: toFlat(real(r)), y: toFlat(imag(r)) }
  }
  return {
    x: truth.lines.flatMap((l) => [Math.cos(TAU * l.frequency), Math.cos(TAU * l.frequency)]),
    y: truth.lines.flatMap((l) => [Math.sin(TAU * l.frequency), -Math.sin(TAU * l.frequency)]),
  }
}

/** The estimator's smoothing knob for the bias–variance sweep: its label, the values to sweep and the current one. */
export function sweepPlan(
  e: Estimator,
  n: number,
): { label: string; values: (string | number)[]; current: string | number } | null {
  switch (e.key) {
    case 'periodogram':
      return { label: 'window', values: [...WINDOW_NAMES], current: e.window }
    case 'welch':
    case 'bartlett':
      return {
        label: 'segment length L',
        values: SEGMENT_LENGTHS.filter((L) => L <= n),
        current: Math.min(e.nperseg, n),
      }
    case 'blackmanTukey':
      return { label: 'max lag M', values: LAGS.filter((M) => M < n), current: e.maxLag }
    case 'multitaper':
      return { label: 'NW (2NW − 1 tapers)', values: NWS, current: e.nw }
    case 'burg':
      return { label: 'AR order p', values: ORDERS.filter((p) => p < n / 4), current: e.order }
    case 'music':
      return null
  }
}

/** The estimator with its smoothing knob set to v. */
function at(e: Estimator, v: string | number): Estimator {
  switch (e.key) {
    case 'periodogram':
      return { ...e, window: String(v) as WindowName }
    case 'welch':
    case 'bartlett':
      return { ...e, nperseg: Number(v) }
    case 'blackmanTukey':
      return { ...e, maxLag: Number(v) }
    case 'multitaper':
      return { ...e, nw: Number(v), tapers: Math.max(1, Math.floor(2 * Number(v)) - 1) }
    case 'burg':
      return { ...e, order: Number(v) }
    case 'music':
      return e
  }
}

export interface SweepInput {
  readonly est: Estimator
  readonly process: Process
  readonly n: number
  readonly seed: number
}

export interface SweepResult {
  readonly input: SweepInput
  readonly label: string
  readonly current: string | number
  readonly rows: { readonly v: string | number; readonly bias2: number; readonly variance: number }[]
}

/** The bias–variance sweep: each knob value on REPLICATES fresh realisations, squared bias and variance in dB². */
export function sweep(input: SweepInput, progress: (fraction: number) => void = () => {}): SweepResult | null {
  const { est, process, n, seed } = input
  const plan = sweepPlan(est, n)
  if (!plan) return null
  const truth = truthOf(process)
  const exclude = truth.lines.map((l) => [l.frequency - 0.005, l.frequency + 0.005] as const)
  const reps = Array.from({ length: REPLICATES }, (_, r) => draw(process, n, `${seed}-${r}`))
  const rows = plan.values.map((v, j) => {
    const estimates = reps.map((xr) => estimate(at(est, v), xr))
    const f = estimates[0]?.f ?? []
    progress((j + 1) / plan.values.length)
    return {
      v,
      ...replicateError(
        f,
        estimates.map((s) => s.values),
        truth.psd(f),
        exclude,
      ),
    }
  })
  return { input, label: plan.label, current: plan.current, rows }
}
