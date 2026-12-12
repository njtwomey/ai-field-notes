/**
 * Synthetic signals and the truths their spectral-estimation figures quote, composed from omai-engine: a coupled pair
 * (an AR(2) input and a delayed, low-passed, noisy output) with its exact spectra and coherence; sinusoids observed at
 * uneven times (random, with gaps, or nightly with seasons); AR processes and sinusoids in white noise with their true
 * one-sided spectra; and the small Lomb–Scargle helpers the engine leaves to the caller (a frequency grid, the spectral
 * window of a sampling pattern and the resampling of uneven data onto a regular grid).
 */
import { armaProcess } from 'omai-engine/datasets'
import { interp } from 'omai-engine/numerics/interpolate'
import { keyFromPath, normal, permutation, uniform } from 'omai-engine/random'
import { frequencyResponse, lfilter } from 'omai-engine/signal'
import { cos, imag, mul, real, reshape, sin, sum, toFlat } from 'omai-engine/tensor'

const TAU = 2 * Math.PI

/** The AR coefficients (φ₁, φ₂) = (2r cos 2πf, −r²) of a pole pair r e^{±2πif}. */
export const poleCoefficients = (radius: number, frequency: number) => [
  2 * radius * Math.cos(TAU * frequency),
  -radius * radius,
]

/** One-sided density factor at fs = 1: 1 at DC and Nyquist, 2 between. */
const side = (f: number) => (Math.abs(f) < 1e-12 || Math.abs(Math.abs(f) - 0.5) < 1e-12 ? 1 : 2)

/** The complex response B/A at frequencies f (cycles per sample), as parallel parts. */
function response(b: readonly number[], a: readonly number[], f: readonly number[]) {
  const h = frequencyResponse(
    { b: [...b], a: [...a] },
    f.map((v) => TAU * v),
  ).h
  return { re: toFlat(real(h)), im: toFlat(imag(h)) }
}

/** The true one-sided PSD of an AR process x_t = Σ φᵢ x_{t−i} + e_t (innovation variance σ²) at f, fs = 1. */
export function arPsdAt(ar: readonly number[], sigma2: number, f: readonly number[]): number[] {
  const g = response([1], [1, ...ar.map((v) => -v)], f)
  return f.map((v, i) => side(v) * sigma2 * ((g.re[i] ?? 0) ** 2 + (g.im[i] ?? 0) ** 2))
}

/** n samples of an AR process with unit innovation variance (omai-engine's armaProcess, burnt in). */
export function arSeries(name: string, ar: readonly number[], n: number): number[] {
  return toFlat(armaProcess(keyFromPath(0, name, 'ar'), { ar: [...ar], n }).data.values)
}

export interface CoupledOptions {
  readonly n: number
  readonly radius: number
  readonly frequency: number
  readonly delay: number
  readonly gain: number
  readonly noise: number
}

/**
 * A pair (x, y): x an AR(2) with unit innovation variance and poles at radius r and frequency f₀; y = h ∗ x + v with
 * h = gain·[¼, ½, ¼] after `delay` samples (a low-pass with a zero at Nyquist, group delay delay + 1) and v white
 * noise of sd `noise`. The first delay + 2 samples are dropped so the filter has a full history. `truth(f)` gives
 * S_xx, S_yy, S_xy = H S_xx and the coherence |H|²S_xx / (|H|²S_xx + S_vv), one-sided at fs = 1.
 */
export function coupledPair(name: string, o: CoupledOptions) {
  const ar = poleCoefficients(o.radius, o.frequency)
  const b = [...new Array<number>(o.delay).fill(0), o.gain / 4, o.gain / 2, o.gain / 4]
  const skip = o.delay + 2
  const raw = toFlat(armaProcess(keyFromPath(0, name, 'x'), { ar, n: o.n + skip }).data.values)
  const hx = toFlat(lfilter(b, [1], raw))
  const v = toFlat(normal(keyFromPath(0, name, 'v'), [o.n]))
  const x = raw.slice(skip)
  const y = x.map((_, i) => (hx[i + skip] ?? 0) + o.noise * (v[i] ?? 0))
  const truth = (f: readonly number[]) => {
    const sxx = arPsdAt(ar, 1, f)
    const H = response(b, [1], f)
    const svv = f.map((v) => side(v) * o.noise * o.noise)
    const gain2 = f.map((_, i) => (H.re[i] ?? 0) ** 2 + (H.im[i] ?? 0) ** 2)
    return {
      sxx,
      syy: f.map((_, i) => (gain2[i] ?? 0) * (sxx[i] ?? 0) + (svv[i] ?? 0)),
      cross: {
        re: f.map((_, i) => (H.re[i] ?? 0) * (sxx[i] ?? 0)),
        im: f.map((_, i) => (H.im[i] ?? 0) * (sxx[i] ?? 0)),
      },
      coherence: f.map((_, i) => {
        const g = (gain2[i] ?? 0) * (sxx[i] ?? 0)
        const total = g + (svv[i] ?? 0)
        return total > 0 ? g / total : 0
      }),
    }
  }
  return { x, y, truth }
}

/** The coherence two independent signals exceed with probability 1 − level when averaged over K segments. */
export const coherenceThreshold = (segments: number, level = 0.95) =>
  segments > 1 ? 1 - (1 - level) ** (1 / (segments - 1)) : 1

/**
 * The delay (samples) from the slope of the cross-spectrum's phase: a weighted least-squares line through the origin
 * fitted to the unwrapped phase at the bins whose coherence C is at least `minCoherence`, weights C/(1 − C).
 */
export function crossSpectralDelay(
  f: readonly number[],
  cross: { readonly re: readonly number[]; readonly im: readonly number[] },
  coh: readonly number[],
  minCoherence = 0.5,
) {
  let num = 0
  let den = 0
  let bins = 0
  let previous: number | undefined
  let offset = 0
  for (let i = 1; i < f.length; i++) {
    const c = coh[i] ?? 0
    if (!(c >= minCoherence) || c >= 1) continue
    let phase = Math.atan2(cross.im[i] ?? 0, cross.re[i] ?? 0) + offset
    if (previous !== undefined) {
      while (phase - previous > Math.PI) {
        phase -= TAU
        offset -= TAU
      }
      while (phase - previous < -Math.PI) {
        phase += TAU
        offset += TAU
      }
    }
    previous = phase
    const w = c / (1 - c)
    const fi = f[i] ?? 0
    num += w * fi * phase
    den += w * fi * fi
    bins++
  }
  return { delay: den > 0 ? -num / (TAU * den) : Number.NaN, bins }
}

export type UnevenSampling = 'random' | 'gaps' | 'seasonal'

export interface UnevenOptions {
  readonly n: number
  readonly span: number
  readonly sampling: UnevenSampling
  readonly gapFraction: number
  readonly frequency: number
  readonly noise: number
  readonly heteroscedastic: boolean
}

/** Sample times over [0, span): uniform, uniform outside three random gaps, or nightly outside a seasonal gap. */
function unevenTimes(name: string, o: UnevenOptions): number[] {
  const { n, span, sampling, gapFraction } = o
  if (sampling === 'seasonal') {
    const year = 365.25
    const days = Math.floor(span)
    const cloud = toFlat(uniform(keyFromPath(0, name, 'clouds'), [days]))
    const jitter = toFlat(normal(keyFromPath(0, name, 'jitter'), [days]))
    const nights: number[] = []
    for (let d = 0; d < days; d++) {
      if ((d % year) / year > 0.6) continue
      if ((cloud[d] ?? 0) < gapFraction) continue
      nights.push(d + 0.3 + (jitter[d] ?? 0) / 24)
    }
    if (nights.length <= n) return nights
    const keep = toFlat(permutation(keyFromPath(0, name, 'keep'), nights.length))
      .slice(0, n)
      .sort((a, b) => a - b)
    return keep.map((i) => nights[i] ?? 0)
  }
  const gaps: [number, number][] = []
  if (sampling === 'gaps' && gapFraction > 0) {
    const g = toFlat(uniform(keyFromPath(0, name, 'gaps'), [6]))
    const shares = [0, 1, 2].map((i) => (g[i] ?? 0) + 0.2)
    const total = shares.reduce((a, b) => a + b, 0)
    const lengths = shares.map((v) => (v / total) * gapFraction * span)
    const free = span - lengths.reduce((a, b) => a + b, 0)
    const cuts = [3, 4, 5].map((i) => (g[i] ?? 0) * free).sort((a, b) => a - b)
    let shift = 0
    cuts.forEach((c, i) => {
      const len = lengths[i] ?? 0
      gaps.push([c + shift, c + shift + len])
      shift += len
    })
  }
  const free = span - gaps.reduce((acc, [a, b]) => acc + b - a, 0)
  const u = toFlat(uniform(keyFromPath(0, name, 'times'), [n]))
  return u
    .map((v) => {
      let t = v * free
      for (const [a, b] of gaps) if (t >= a) t += b - a
      return t
    })
    .sort((a, b) => a - b)
}

/**
 * A sinusoid of unit amplitude at `frequency` (random phase) in Gaussian noise, observed at uneven times; with
 * `heteroscedastic`, each sample has its own noise sd between noise/2 and 2·noise (its error bar dy).
 */
export function unevenSinusoid(name: string, o: UnevenOptions) {
  const t = unevenTimes(name, o)
  const m = t.length
  const scale = toFlat(uniform(keyFromPath(0, name, 'dy'), [Math.max(m, 1)]))
  const dy = t.map((_, i) => (o.heteroscedastic ? o.noise * 4 ** ((scale[i] ?? 0.5) - 0.5) : o.noise))
  const phase = TAU * (toFlat(uniform(keyFromPath(0, name, 'phase'), [1]))[0] ?? 0)
  const eps = toFlat(normal(keyFromPath(0, name, 'noise'), [Math.max(m, 1)]))
  const clean = (time: number) => Math.sin(TAU * o.frequency * time + phase)
  const y = t.map((time, i) => clean(time) + (dy[i] ?? 0) * (eps[i] ?? 0))
  return { t, y, dy, clean }
}

/** The Lomb–Scargle frequency grid: spacing 1/(samplesPerPeak · T) from half a spacing up to `maximum`. */
export function lombScargleGrid(t: readonly number[], samplesPerPeak: number, maximum: number): number[] {
  const T = Math.max(...t) - Math.min(...t)
  const df = 1 / (samplesPerPeak * T)
  const lo = 0.5 * df
  const count = Math.max(1, 1 + Math.round((maximum - lo) / df))
  return Array.from({ length: count }, (_, k) => lo + k * df)
}

/** The spectral window of a sampling pattern, |(1/n) Σ e^{−2πif tᵢ}|², at each frequency f. */
export function spectralWindow(t: readonly number[], f: readonly number[]): number[] {
  const phase = mul(
    reshape(
      f.map((v) => TAU * v),
      [-1, 1],
    ),
    reshape([...t], [1, -1]),
  )
  const c = toFlat(sum(cos(phase), 1))
  const s = toFlat(sum(sin(phase), 1))
  const n2 = t.length * t.length
  return c.map((v, i) => (v * v + (s[i] ?? 0) ** 2) / n2)
}

/**
 * Uneven samples put on a regular grid of spacing dt from the first time: by linear interpolation, or zero-filled
 * (each sample, less the mean, added to its nearest grid point and averaged where several land; the rest zero).
 */
export function gridSamples(t: readonly number[], y: readonly number[], dt: number, method: 'linear' | 'zero-fill') {
  const order = t.map((_, i) => i).sort((a, b) => (t[a] ?? 0) - (t[b] ?? 0))
  const st = order.map((i) => t[i] ?? 0)
  const sy = order.map((i) => y[i] ?? 0)
  const t0 = st[0] ?? 0
  const m = Math.floor(((st[st.length - 1] ?? t0) - t0) / dt) + 1
  if (method === 'linear') {
    const keep = st.map((_, i) => i).filter((i) => i === 0 || (st[i] ?? 0) > (st[i - 1] ?? 0))
    const grid = Array.from({ length: m }, (_, k) => t0 + k * dt)
    return toFlat(
      interp(
        grid,
        keep.map((i) => st[i] ?? 0),
        keep.map((i) => sy[i] ?? 0),
      ),
    )
  }
  const mean = sy.reduce((a, b) => a + b, 0) / Math.max(sy.length, 1)
  const out = new Array<number>(m).fill(0)
  const counts = new Array<number>(m).fill(0)
  st.forEach((time, i) => {
    const k = Math.min(m - 1, Math.round((time - t0) / dt))
    out[k] = (out[k] ?? 0) + (sy[i] ?? 0) - mean
    counts[k] = (counts[k] ?? 0) + 1
  })
  return out.map((v, k) => ((counts[k] ?? 0) > 1 ? v / (counts[k] ?? 1) : v))
}
