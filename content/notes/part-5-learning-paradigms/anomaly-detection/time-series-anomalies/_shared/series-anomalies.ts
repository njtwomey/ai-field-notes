/**
 * Figure helpers for the time-series anomaly notes, composed from omai-engine: a seasonal series whose expected
 * pattern is known (datasets `seasonalSeries`), point, contextual and collective anomalies injected into it and three
 * detectors that each see one kind; the four intervention models (additive, innovational, level shift, temporary
 * change) on an AR(1) series (datasets `armaProcess`, timeseries `fitAr`); and an online forecast-residual detector on
 * a fitted Holt-Winters model (timeseries `etsFit`, `etsFilter`).
 *
 * `forecastResidualDetector` stands in for a missing engine method (OMAI_ENGINE_GAPS.md, time-series-anomalies-1): a
 * one-step-ahead residual monitor that can replace each flagged value by its forecast before the model sees it.
 */
import { generate } from 'omai-engine/data'
import { armaProcess, seasonalSeries } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { medfilt } from 'omai-engine/signal'
import { mean, std } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { etsFilter, etsFit, fitAr, type EtsFit, type EtsParameters, type EtsSpec } from 'omai-engine/timeseries'

type Flat = Parameters<typeof toFlat>[0]

/** A seasonal series with its expected pattern (trend plus seasonal component) and the noise level. */
export interface SeasonalBase {
  /** The observed series. */
  readonly y: number[]
  /** The expected value at each time: the generator's trend plus seasonal component. */
  readonly expected: number[]
  /** The period of the season in steps. */
  readonly period: number
}

/** Options of {@link seasonalBase}. */
export interface SeasonalOptions {
  readonly n: number
  readonly period: number
  /** The largest seasonal swing about the level. */
  readonly amplitude: number
  /** The standard deviation of the noise innovations. */
  readonly noise: number
  /** The AR(1) coefficient of the noise (0 for white noise). */
  readonly phi: number
  /** The number of Fourier harmonics in the seasonal pattern (default 2). */
  readonly harmonics?: number
}

/** A level-10 series with a smooth season and AR(1) noise, from the engine's `seasonalSeries` generator. */
export function seasonalBase(seed: number, o: SeasonalOptions): SeasonalBase {
  const g = generate(seasonalSeries, {
    knobs: {
      n: o.n,
      period: o.period,
      harmonics: o.harmonics ?? 2,
      amplitude: o.amplitude,
      trend: 0,
      noise: o.noise,
      phi: o.phi,
    },
    key: keyFromPath(seed, 0),
  })
  const latents = g.truth.latents ?? {}
  const trend = Array.from(toFlat(latents['trend'] as Flat))
  const seasonal = Array.from(toFlat(latents['seasonal'] as Flat))
  return {
    y: Array.from(toFlat(g.data.values)),
    expected: trend.map((v, i) => v + (seasonal[i] ?? 0)),
    period: o.period,
  }
}

// ------------------------------------------------------------------------------------------- point, contextual, collective

/** The anomalies injected by {@link injectKinds}; a missing entry is not injected. */
export interface KindSpec {
  /** A point anomaly: the value at time t is replaced. */
  readonly point?: { readonly t: number; readonly value: number }
  /** A contextual anomaly: the value at time t is replaced (by one that is normal elsewhere in the season). */
  readonly contextual?: { readonly t: number; readonly value: number }
  /** A collective anomaly: `length` values from `start` are raised by `offset` (in the series' units). */
  readonly collective?: { readonly start: number; readonly length: number; readonly offset: number }
}

/** The time span [from, to) of each injected anomaly. */
export type Spans = Partial<Record<'point' | 'contextual' | 'collective', readonly [number, number]>>

/** A copy of the series with the anomalies of `spec` injected, and where they are. */
export function injectKinds(y: readonly number[], spec: KindSpec): { y: number[]; spans: Spans } {
  const out = [...y]
  const spans: Spans = {}
  const { point, contextual, collective } = spec
  if (collective) {
    const to = Math.min(out.length, collective.start + collective.length)
    for (let t = collective.start; t < to; t++) out[t] = (out[t] ?? 0) + collective.offset
    spans.collective = [collective.start, to]
  }
  if (contextual) {
    out[contextual.t] = contextual.value
    spans.contextual = [contextual.t, contextual.t + 1]
  }
  if (point) {
    out[point.t] = point.value
    spans.point = [point.t, point.t + 1]
  }
  return { y: out, spans }
}

/** One detector's output: a statistic per time, its limits and the times it flags. */
export interface DetectorTrace {
  /** The times at which the statistic is defined. */
  readonly t: number[]
  readonly stat: number[]
  /** The statistic is flagged outside [lower, upper]. */
  readonly lower: number
  readonly upper: number
  /** The times flagged (for a window statistic, the window's centre). */
  readonly flagged: number[]
  /** A window statistic at t covers t - reach … t + reach; 0 for a pointwise statistic. */
  readonly reach: number
}

/** The three detectors of the anomaly-types figure. */
export interface KindDetectors {
  /** The value itself against mean ± 3 SD of the whole series. */
  readonly global: DetectorTrace
  /** The deviation from the expected pattern against ± 3 sigma. */
  readonly residual: DetectorTrace
  /** The median deviation over a centred window of w steps against ± 3 sigma sqrt(pi / (2 w)). */
  readonly window: DetectorTrace
}

/**
 * Run the three detectors on a series whose expected pattern and noise level sigma (white noise) are known.
 *
 * @param y - The series (with anomalies).
 * @param expected - The expected value at each time.
 * @param sigma - The noise standard deviation.
 * @param w - The window length of the collective detector (odd).
 * @param k - The threshold in standard deviations (3 in the figure).
 */
export function kindDetectors(
  y: readonly number[],
  expected: readonly number[],
  sigma: number,
  w: number,
  k = 3,
): KindDetectors {
  const times = y.map((_, i) => i)
  const flag = (t: readonly number[], s: readonly number[], lo: number, hi: number) =>
    t.filter((_, i) => (s[i] ?? 0) < lo || (s[i] ?? 0) > hi)
  const m = mean([...y])
  const s = std([...y], { ddof: 1 })
  const resid = y.map((v, i) => v - (expected[i] ?? 0))
  // The running median of the deviations (engine medfilt, zero-padded at the ends) and its large-sample standard
  // deviation sigma sqrt(pi / (2w)) for Gaussian noise.
  const medians = Array.from(toFlat(medfilt(resid, w) as Flat))
  const wLim = k * sigma * Math.sqrt(Math.PI / (2 * w))
  const reach = (w - 1) / 2
  return {
    global: {
      t: times,
      stat: [...y],
      lower: m - k * s,
      upper: m + k * s,
      flagged: flag(times, y, m - k * s, m + k * s),
      reach: 0,
    },
    residual: {
      t: times,
      stat: resid,
      lower: -k * sigma,
      upper: k * sigma,
      flagged: flag(times, resid, -k * sigma, k * sigma),
      reach: 0,
    },
    window: { t: times, stat: medians, lower: -wLim, upper: wLim, flagged: flag(times, medians, -wLim, wLim), reach },
  }
}

/** Which injected anomalies a detector catches: a flag inside the span or a flagged window overlapping it. */
export function caught(trace: DetectorTrace, spans: Spans): string[] {
  const names = ['point', 'contextual', 'collective'] as const
  return names.filter((name) => {
    const span = spans[name]
    if (!span) return false
    const [from, to] = span
    return trace.flagged.some((c) => c + trace.reach >= from && c - trace.reach < to)
  })
}

/** Flags that overlap no injected anomaly. */
export function falseAlarms(trace: DetectorTrace, spans: Spans): number {
  const all = Object.values(spans)
  return trace.flagged.filter((c) => !all.some(([from, to]) => c + trace.reach >= from && c - trace.reach < to)).length
}

// ------------------------------------------------------------------------------------------- intervention models on AR(1)

/** The four outlier models of time-series statistics. */
export type OutlierType = 'additive' | 'innovational' | 'level' | 'temporary'

/** An AR(1) series with one intervention, its one-step residuals and AR(1) fits with and without it. */
export interface OutlierEffect {
  /** The clean series x_t. */
  readonly x: number[]
  /** The contaminated series y_t. */
  readonly y: number[]
  /** The innovations epsilon_t of the clean series. */
  readonly innovations: number[]
  /** The one-step residuals e_t = y_t - phi y_(t-1) with the true phi (NaN at t = 0). */
  readonly residuals: number[]
  /** The Yule-Walker estimates of phi from the clean and the contaminated series. */
  readonly phiClean: number
  readonly phiContaminated: number
}

/**
 * Simulate x_t = phi x_(t-1) + epsilon_t (unit innovation variance, engine `armaProcess`) and add one intervention of
 * size omega at t0: an additive outlier (y_t0 only), an innovational outlier (omega phi^(t - t0) from t0), a level shift
 * (omega from t0) or a temporary change (omega delta^(t - t0) from t0).
 */
export function outlierEffect(
  seed: number,
  n: number,
  phi: number,
  type: OutlierType,
  t0: number,
  omega: number,
  delta: number,
): OutlierEffect {
  const g = armaProcess(keyFromPath(seed, 1), { ar: [phi], n, sigma: 1 })
  const x = Array.from(toFlat(g.data.values))
  const innovations = Array.from(toFlat((g.truth.latents ?? {})['innovations'] as Flat))
  const effect = (t: number): number => {
    if (t < t0) return 0
    switch (type) {
      case 'additive':
        return t === t0 ? omega : 0
      case 'innovational':
        return omega * phi ** (t - t0)
      case 'level':
        return omega
      case 'temporary':
        return omega * delta ** (t - t0)
    }
  }
  const y = x.map((v, t) => v + effect(t))
  const residuals = y.map((v, t) => (t === 0 ? NaN : v - phi * (y[t - 1] ?? 0)))
  return {
    x,
    y,
    innovations,
    residuals,
    phiClean: fitAr(x, 1).ar[0] ?? NaN,
    phiContaminated: fitAr(y, 1).ar[0] ?? NaN,
  }
}

// ------------------------------------------------------------------------------------------- forecast-residual detection

/** A Holt-Winters model ETS(A, N, A) fitted by maximum likelihood (engine `etsFit`) to the first `train` values. */
export function fitSeasonalModel(y: readonly number[], train: number, period: number): EtsFit {
  const spec: EtsSpec = { error: 'add', trend: 'none', seasonal: 'add', period }
  return etsFit(y.slice(0, train), spec)
}

/** Options of {@link forecastResidualDetector}. */
export interface ResidualDetectorOptions {
  /** The first time monitored (earlier values only drive the model). */
  readonly start: number
  /** Flag |z_t| > tau. */
  readonly tau: number
  /** The scale of the one-step forecast error. */
  readonly sigma: number
  /** Replace each flagged value by its forecast before the model updates on it. */
  readonly protect: boolean
}

/** The trace of {@link forecastResidualDetector}. */
export interface ResidualDetection {
  /** The one-step forecast of each value, made before it was seen (NaN before `start`). */
  readonly forecast: number[]
  /** The standardised residual z_t = (y_t - forecast_t) / sigma (NaN before `start`). */
  readonly z: number[]
  /** The flagged times. */
  readonly flagged: number[]
}

/**
 * Stand-in for a missing engine method: monitor a series with the one-step forecasts of an ETS model (engine
 * `etsFilter`), standardise each residual by sigma and flag |z_t| > tau. With `protect`, a flagged value is replaced by
 * its forecast and the filter rerun from there, so the anomaly never enters the model's state.
 */
export function forecastResidualDetector(
  y: readonly number[],
  spec: EtsSpec,
  params: EtsParameters,
  o: ResidualDetectorOptions,
): ResidualDetection {
  const n = y.length
  const used = [...y]
  const forecast = new Array<number>(n).fill(NaN)
  const z = new Array<number>(n).fill(NaN)
  const flagged: number[] = []
  let run = etsFilter(used, spec, params)
  for (let t = o.start; t < n; t++) {
    const f = run.fitted[t] ?? NaN
    forecast[t] = f
    z[t] = ((y[t] ?? 0) - f) / o.sigma
    if (Math.abs(z[t] ?? 0) > o.tau) {
      flagged.push(t)
      if (o.protect) {
        used[t] = f
        run = etsFilter(used, spec, params)
      }
    }
  }
  return { forecast, z, flagged }
}
