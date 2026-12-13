/**
 * Specimens of omai-engine's descriptive statistics (stats, timeseries, sampling): histogram bin rules and Gaussian
 * KDE, the nine Hyndman–Fan quantile definitions, the autocorrelation function by a direct sum and by FFT, running
 * moments by Welford's update, bootstrap intervals, rank correlations and Kish's effective sample size.
 */
import { normal as normalLaw } from 'omai-engine/dists'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { autocorrelation, importanceEss } from 'omai-engine/sampling'
import {
  bootstrap,
  ecdf,
  gaussianKde,
  histogram as histogramOf,
  kendallTau,
  mean,
  median,
  momentState,
  pearson,
  push,
  quantile,
  spearman,
  type BinRule,
  type MomentState,
  type QuantileMethod,
} from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { acf } from 'omai-engine/timeseries'
import { slot } from '@lab/kit/plot/data'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import {
  DraggablePoints,
  Equation,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { useCallback, useMemo } from 'react'

/** n standard normal draws from a named key. */
const standardNormals = (seed: number, name: string, n: number) => toFlat(normal(keyFromPath(seed, name), [n]))

/** A skewed sample: a mixture of two Gaussians (70% at 0 with sd 1, 30% at 3 with sd 0.6). */
function mixtureSample(n: number, seed: number): number[] {
  const z = standardNormals(seed, 'mixture/z', n)
  const pick = toFlat(uniform(keyFromPath(seed, 'mixture/pick'), [n]))
  return z.map((v, i) => ((pick[i] ?? 0) < 0.7 ? v : 3 + 0.6 * v))
}

/** n evenly spaced points from lo to hi. */
const grid = (lo: number, hi: number, n: number) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))

/** The smallest and largest of a non-empty list, padded by a share of the spread. */
function spanOf(values: readonly number[], pad = 0.05): [number, number] {
  let lo = Number.POSITIVE_INFINITY
  let hi = Number.NEGATIVE_INFINITY
  for (const v of values)
    if (Number.isFinite(v)) {
      lo = Math.min(lo, v)
      hi = Math.max(hi, v)
    }
  if (!(hi > lo)) return [lo - 1, hi + 1]
  const d = (hi - lo) * pad
  return [lo - d, hi + d]
}

// ---------------------------------------------------------------------------------------------------------------------

type RuleKey = 'fd' | 'sturges' | 'count' | 'width'
const RULE_OPTIONS: { value: RuleKey; label: string }[] = [
  { value: 'fd', label: 'Freedman–Diaconis' },
  { value: 'sturges', label: 'Sturges' },
  { value: 'count', label: 'count' },
  { value: 'width', label: 'width' },
]
type Bandwidth = 'scott' | 'silverman'

export function HistogramSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    n: 300,
    rule: 'fd' as RuleKey,
    count: 20,
    width: 0.4,
    bandwidth: 'scott' as Bandwidth,
  })
  const x = useMemo(() => mixtureSample(v.n, 1), [v.n])
  const h = useMemo(() => {
    // A width rule is edges from the minimum in steps of the width (the engine's rules are counts or names).
    let bins: number | BinRule | number[]
    if (v.rule === 'count') bins = v.count
    else if (v.rule === 'width') {
      const [lo, hi] = [Math.min(...x), Math.max(...x)]
      const k = Math.max(1, Math.ceil((hi - lo) / v.width))
      bins = Array.from({ length: k + 1 }, (_, i) => lo + i * v.width)
    } else bins = v.rule
    const r = histogramOf(x, { bins, density: true })
    const edges = toFlat(r.edges)
    return { edges, density: toFlat(r.counts) }
  }, [x, v.rule, v.count, v.width])
  const ts = useMemo(() => grid(-4, 6, 241), [])
  const k = useMemo(() => {
    const fit = gaussianKde(x, { bandwidth: v.bandwidth })
    // The kernel's standard deviation h: the bandwidth factor times the sample's.
    return { density: toFlat(fit.evaluate(ts)), h: Math.sqrt(toFlat(fit.covariance)[0] ?? Number.NaN) }
  }, [x, ts, v.bandwidth])
  const yFit = useMemo((): [number, number] => [0, 1.08 * Math.max(...h.density, ...k.density)], [h, k])
  const yRange = useHeldRange(yFit, String(v.n))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(x, { bins: h.edges, density: true, colour: slot(t, 0), name: 'histogram (density)', opacity: 0.6 }),
          lines([{ name: `KDE (${v.bandwidth})`, x: ts, y: k.density, colour: slot(t, 1), width: 2 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [-4, 6] }, y: { label: 'density', limits: yRange } },
      ),
    [x, h, ts, k, v.bandwidth, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Histogram and KDE of a two-component mixture"
      purpose="A bin rule picks the bin width from the data (Sturges from n alone, Freedman–Diaconis from the IQR too); a kernel density estimate replaces the bins by a smooth bump per point of width h."
      controls={
        <>
          <NumberField label="n" value={v.n} onChange={(n) => set({ n })} min={20} max={3000} step={10} integer />
          <Select label="bin rule" value={v.rule} options={RULE_OPTIONS} onChange={(rule) => set({ rule })} />
          {v.rule === 'count' && (
            <NumberField
              label="bins"
              value={v.count}
              onChange={(count) => set({ count })}
              min={1}
              max={80}
              step={1}
              integer
            />
          )}
          {v.rule === 'width' && (
            <NumberField
              label="width"
              value={v.width}
              onChange={(width) => set({ width })}
              min={0.05}
              max={2}
              step={0.05}
            />
          )}
          <Select
            label="KDE bandwidth"
            value={v.bandwidth}
            options={[
              { value: 'scott', label: 'Scott' },
              { value: 'silverman', label: 'Silverman' },
            ]}
            onChange={(bandwidth) => set({ bandwidth })}
          />
        </>
      }
      readouts={[
        { label: 'bins', value: String(h.edges.length - 1) },
        { label: 'bin width', value: ((h.edges[1] ?? 0) - (h.edges[0] ?? 0)).toPrecision(3) },
        { label: 'KDE bandwidth h', value: k.h.toPrecision(3) },
      ]}
      caption="A skewed mixture: 70% N(0, 1) and 30% N(3, 0.6²). Sturges' rule grows with log n only, so with large n it over-smooths the second mode; Freedman–Diaconis narrows its bins as n grows. Silverman's bandwidth is a little narrower than Scott's."
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}

const QS = grid(0, 1, 401)
const QUANTILE_METHODS: QuantileMethod[] = [
  'inverted_cdf',
  'averaged_inverted_cdf',
  'closest_observation',
  'interpolated_inverted_cdf',
  'hazen',
  'weibull',
  'linear',
  'median_unbiased',
  'normal_unbiased',
]
const QUANTILE_OPTIONS = QUANTILE_METHODS.map((m) => ({ value: m, label: String(m).replace(/_/g, '-') }))

export function QuantileSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ n: 5, method: 'inverted_cdf' as QuantileMethod })
  const { n, method } = v
  const x = useMemo(() => [...mixtureSample(n, 7)].sort((a, b) => a - b), [n])
  const curves = useMemo(() => {
    const e = ecdf(x)
    return {
      px: toFlat(e.probabilities),
      py: toFlat(e.quantiles),
      chosen: toFlat(quantile(x, QS, { method })),
      linear: toFlat(quantile(x, QS, { method: 'linear' })),
    }
  }, [x, method])
  const yRange = useHeldRange(spanOf([...curves.chosen, ...curves.linear, ...curves.py]), String(n))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'order statistics at k/n', x: curves.px, y: curves.py, colour: t.muted, size: 8 }]),
          lines([
            { name: String(method).replace(/_/g, '-'), x: QS, y: curves.chosen, colour: slot(t, 0), width: 2 },
            ...(method !== 'linear'
              ? [{ name: 'linear', x: QS, y: curves.linear, colour: slot(t, 1), dash: 'dashed' as const }]
              : []),
          ]),
        ],
        { figure: fig, x: { label: 'q', limits: [0, 1] }, y: { label: 'Q(q)', limits: yRange } },
      ),
    [curves, method, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sample quantile functions"
      purpose="The nine Hyndman–Fan quantile definitions (numpy.quantile's methods) differ only in how they place and interpolate the order statistics; they disagree most for small n and near q = 0 and 1."
      controls={
        <>
          <NumberField label="n" value={n} onChange={(m) => set({ n: m })} min={1} max={12} step={1} integer />
          <Select
            label="method (Hyndman–Fan)"
            value={method}
            options={QUANTILE_OPTIONS}
            onChange={(m) => set({ method: m })}
          />
        </>
      }
      readouts={[{ label: 'median', value: quantile(x, 0.5, { method }).toPrecision(4) }]}
      caption="The dots are the order statistics x₍ₖ₎ at q = k/n (the empirical cdf's jumps). Step methods (inverted-cdf, closest-observation, …) jump between them; the continuous ones interpolate. The dashed line is linear, the default."
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}

const MAX_LAG = 40
const LAGS = Array.from({ length: MAX_LAG + 1 }, (_, k) => k)

export function AutocorrelationSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ phi: 0.8, n: 2000 })
  const { phi, n } = v
  const series = useMemo(() => {
    // AR(1): xₜ = φ xₜ₋₁ + εₜ, whose autocorrelation is φ^k.
    const e = standardNormals(0, 'ar1', n)
    const x = new Array<number>(n)
    x[0] = (e[0] ?? 0) / Math.sqrt(1 - phi * phi)
    for (let s = 1; s < n; s++) x[s] = phi * (x[s - 1] ?? 0) + (e[s] ?? 0)
    return x
  }, [phi, n])
  const result = useMemo(() => {
    const t0 = performance.now()
    // timeseries.acf: the direct O(n²) sum of lagged products (statsmodels' acf).
    const direct = acf(series, n - 1).acf
    const t1 = performance.now()
    // sampling.autocorrelation: every lag at once by FFT (ArviZ's autocorr).
    const fft = toFlat(autocorrelation(series))
    const t2 = performance.now()
    let maxDiff = 0
    for (let k = 0; k < n; k++) maxDiff = Math.max(maxDiff, Math.abs((direct[k] ?? 0) - (fft[k] ?? 0)))
    return { acf: fft.slice(0, MAX_LAG + 1), directMs: t1 - t0, fftMs: t2 - t1, maxDiff }
  }, [series, n])
  const theory = useMemo(() => LAGS.map((k) => phi ** k), [phi])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ x: [-0.5, MAX_LAG + 0.5], y: [0, 0], colour: t.muted, width: 1 }]),
          histogram(LAGS, {
            bins: LAGS.flatMap((k) => [k - 0.35, k + 0.35]),
            weights: LAGS.map((k) => result.acf[k] ?? 0),
            colour: slot(t, 0),
            name: 'sample ACF',
          }),
          lines([{ name: 'φ^k', x: LAGS, y: theory, colour: slot(t, 1), dash: 'dashed' }]),
        ],
        { figure: fig, x: { label: 'lag k', limits: [-0.5, MAX_LAG + 0.5] }, y: { label: 'ρ̂(k)', limits: [-1, 1] } },
      ),
    [result, theory, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sample autocorrelation of an AR(1) series"
      purpose="An AR(1) series has autocorrelation φ^k; the FFT computes all n sample lags in O(n log n) and gives the same values as the O(n²) direct sum."
      controls={
        <>
          <NumberField label="φ" value={phi} onChange={(p) => set({ phi: p })} min={-0.95} max={0.95} />
          <NumberField label="n" value={n} onChange={(m) => set({ n: m })} min={200} max={20000} step={200} integer />
        </>
      }
      readouts={[
        { label: 'all lags, direct (acf)', value: `${result.directMs.toFixed(1)} ms` },
        { label: 'all lags, FFT (autocorrelation)', value: `${result.fftMs.toFixed(1)} ms` },
        { label: 'max |direct − FFT|', value: result.maxDiff.toExponential(1) },
      ]}
      caption="xₜ = φ xₜ₋₁ + εₜ. Negative φ alternates the sign of the ACF. Raise n to 20 000 and the direct method's time grows a hundredfold while the FFT's barely moves."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}

export function RunningMomentsSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ logOffset: 8 })
  const offset = v.logOffset === 0 ? 0 : 10 ** v.logOffset
  const n = 2000
  const { means, sds, steps } = useMemo(() => {
    const x = standardNormals(0, 'welford', n).map((z) => offset + 2 * z)
    // Welford's one-pass update, one observation at a time; the state after k values gives the running moments.
    const states: MomentState[] = []
    let s = momentState()
    for (const value of x) {
      s = push(s, value)
      states.push(s)
    }
    return {
      steps: states.map((st) => st.n),
      means: states.map((st) => st.mean - offset),
      sds: states.map((st) => (st.n > 1 ? Math.sqrt(st.m2 / (st.n - 1)) : Number.NaN)),
    }
  }, [offset])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'running mean − offset', x: steps, y: means, colour: slot(t, 0) },
            { name: 'running sd (n − 1)', x: steps, y: sds, colour: slot(t, 1) },
            { name: 'true sd', x: [1, n], y: [2, 2], colour: t.muted, dash: 'dashed', width: 1 },
          ]),
        ],
        { figure: fig, x: { label: 'n', limits: [1, n] }, y: { label: 'value', limits: [-1, 4] } },
      ),
    [steps, means, sds, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Running mean and standard deviation"
      purpose="Welford's update keeps the running variance accurate when every value carries a large offset, where the textbook Σx² − (Σx)²/n would cancel catastrophically."
      controls={
        <NumberField
          label="offset (log₁₀), to test accuracy"
          value={v.logOffset}
          onChange={(logOffset) => set({ logOffset })}
          min={0}
          max={12}
          step={1}
          integer
        />
      }
      readouts={[{ label: 'final sd', value: (sds[n - 1] ?? Number.NaN).toPrecision(6) }]}
      caption="2000 draws of offset + 2z, pushed one at a time into a moment state. The defaults add 10⁸ to every value and the running sd still settles on 2. Push it to 10¹²: each value then keeps only about four decimal places, and the running sd still settles on 2."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}

type Statistic = 'median' | 'mean'

export function BootstrapSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ n: 40, resamples: 2000, statistic: 'median' as Statistic })
  const x = useMemo(() => mixtureSample(v.n, 3), [v.n])
  const b = useMemo(() => {
    const stat = v.statistic === 'median' ? (s: Float64Array) => median(s) : (s: Float64Array) => mean(s)
    const r = bootstrap([x], stat, { method: 'percentile', nResamples: v.resamples, seed: 0 })
    const est = r.estimate
    const [lo, hi] = est.interval ?? [Number.NaN, Number.NaN]
    // The basic interval reflects the percentile one about the estimate (as the engine's method: 'basic' does).
    return {
      estimate: est.value,
      standardError: est.standardError ?? Number.NaN,
      bias: r.bias,
      replicates: toFlat(r.distribution),
      percentile: [lo, hi] as const,
      basic: [2 * est.value - hi, 2 * est.value - lo] as const,
    }
  }, [x, v.resamples, v.statistic])
  const [lo, hi] = b.percentile
  const [blo, bhi] = b.basic
  // The top of the density axis: the tallest bin of the Freedman–Diaconis histogram of the replicates, with room.
  const top = useMemo(
    () => 1.1 * Math.max(...toFlat(histogramOf(b.replicates, { bins: 'fd', density: true }).counts)),
    [b],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(b.replicates, { bins: 'fd', density: true, colour: slot(t, 0), name: 'replicates', opacity: 0.7 }),
          lines([
            {
              name: '95% percentile interval',
              x: [lo, lo, Number.NaN, hi, hi],
              y: [0, top, Number.NaN, 0, top],
              colour: t.fg,
              dash: 'dashed',
              width: 1,
            },
          ]),
          points([{ name: 'estimate', x: [b.estimate], y: [0], colour: t.fg, size: 10 }]),
        ],
        { figure: fig, x: { label: `bootstrap ${v.statistic}` }, y: { label: 'density', limits: [0, top] } },
      ),
    [b, lo, hi, top, v.statistic, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bootstrap distribution with 95% percentile interval"
      purpose="Resampling the data with replacement and recomputing the statistic approximates its sampling distribution, whose spread gives a standard error and intervals."
      controls={
        <>
          <NumberField
            label="sample size"
            value={v.n}
            onChange={(n) => set({ n })}
            min={5}
            max={400}
            step={5}
            integer
          />
          <NumberField
            label="resamples"
            value={v.resamples}
            onChange={(resamples) => set({ resamples })}
            min={100}
            max={20000}
            step={100}
            integer
          />
          <Select
            label="statistic"
            value={v.statistic}
            options={[
              { value: 'median', label: 'median' },
              { value: 'mean', label: 'mean' },
            ]}
            onChange={(statistic) => set({ statistic })}
          />
        </>
      }
      readouts={[
        { label: 'estimate', value: b.estimate.toPrecision(4) },
        { label: 'standard error', value: b.standardError.toPrecision(3) },
        { label: 'bias', value: b.bias.toPrecision(2) },
        { label: '95% percentile', value: `[${lo.toPrecision(3)}, ${hi.toPrecision(3)}]` },
        { label: '95% basic', value: `[${blo.toPrecision(3)}, ${bhi.toPrecision(3)}]` },
      ]}
      caption="The percentile interval (dashed lines) is the 2.5% and 97.5% quantiles of the replicates; the basic interval reflects them about the estimate. The median of a small sample has a lumpy bootstrap distribution, because it can only take a few sample values; the mean's is smooth."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}

export function RankCorrelationSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ strength: 0.7, outlier: true as boolean, ox: 3.2, oy: -6 })
  const { strength, outlier, ox, oy } = v
  const { x, y } = useMemo(() => {
    const a = standardNormals(0, 'ranks/a', 60)
    const e = standardNormals(0, 'ranks/e', 60)
    // A monotone but nonlinear relation, y = exp(x) with noise.
    return { x: a, y: a.map((u, i) => Math.exp(strength * u + (1 - strength) * (e[i] ?? 0))) }
  }, [strength])
  const all = useMemo(() => (outlier ? { x: [...x, ox], y: [...y, oy] } : { x, y }), [x, y, outlier, ox, oy])
  const r = useMemo(
    () => ({
      pearson: pearson(all.x, all.y).statistic,
      spearman: spearman(all.x, all.y).statistic,
      kendall: kendallTau(all.x, all.y).statistic,
    }),
    [all],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'points', x, y, colour: slot(t, 0) }]),
          ...(outlier ? [points([{ name: 'outlier', x: [ox], y: [oy], colour: t.fg, size: 10 }])] : []),
        ],
        { figure: fig, x: { label: 'x', limits: [-3, 4] }, y: { label: 'y', limits: [-8, 12] } },
      ),
    [x, y, outlier, ox, oy, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="y = exp(x) with noise"
      purpose="Rank correlations measure any monotone relation, not only a linear one, and one outlier moves Pearson's r far more than Spearman's ρ or Kendall's τ."
      controls={
        <>
          <NumberField label="signal share" value={strength} onChange={(s) => set({ strength: s })} min={0} max={1} />
          <Toggle label="one outlier" value={outlier} onChange={(o) => set({ outlier: o })} />
        </>
      }
      readouts={[
        { label: 'Pearson r', value: r.pearson.toFixed(3) },
        { label: 'Spearman ρ', value: r.spearman.toFixed(3) },
        { label: 'Kendall τ_b', value: r.kendall.toFixed(3) },
      ]}
      caption="Drag the outlier (ink): Pearson swings with its value, the rank correlations only with its rank. Switch the outlier off to compare; at signal share 1 the relation is exactly monotone and Spearman and Kendall are 1 while Pearson is not."
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.1}
        build={build}
        overlay={
          outlier ? (
            <DraggablePoints
              points={[[ox, oy]]}
              onChange={(p) => {
                const q = p[0]
                if (q) set({ ox: Number(q[0].toFixed(2)), oy: Number(q[1].toFixed(2)) })
              }}
              constrain={inBox([-3, 4], [-8, 12])}
              colour={t.fg}
              labels={['outlier']}
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}

export function ImportanceSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ shift: 1 })
  const shift = v.shift
  const n = 2000
  const { ess, weights, xs } = useMemo(() => {
    // Target N(0, 1), proposal N(shift, 1): log w = log p(x) − log q(x).
    const draws = standardNormals(0, 'importance', n).map((z) => z + shift)
    const lp = toFlat(normalLaw(0, 1).logProb(draws))
    const lq = toFlat(normalLaw(shift, 1).logProb(draws))
    const logW = lp.map((l, i) => l - (lq[i] ?? 0))
    const top = Math.max(...logW)
    return { ess: importanceEss(logW), weights: logW.map((l) => Math.exp(l - top)), xs: draws }
  }, [shift])
  const theory = Math.exp(-shift * shift) * n
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [points([{ name: 'importance weights', x: xs, y: weights, colour: slot(t, 0), size: 4, opacity: 0.6 }])],
        {
          figure: fig,
          x: { label: 'draw x', limits: [-4, 8] },
          y: { label: 'weight / max weight', limits: [0, 1] },
        },
      ),
    [xs, weights, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Importance weights, target N(0, 1), proposal N(shift, 1)"
      purpose="As the proposal moves away from the target, a few draws take almost all the weight, and Kish's effective sample size falls like n·exp(−shift²)."
      controls={
        <NumberField label="proposal shift" value={shift} onChange={(s) => set({ shift: s })} min={0} max={4} />
      }
      caption="2000 draws from N(shift, 1) weighted by p(x)/q(x) for the target p = N(0, 1), scaled so the largest weight is 1. At shift 0 every weight is 1; at shift 3 a handful of draws in the proposal's left tail carry the estimate."
    >
      <div className="flex flex-col gap-2">
        <Equation>
          {tex`\mathrm{ESS} = \frac{(\sum_i w_i)^2}{\sum_i w_i^2} = ${live(ess, { digits: 4, strong: true })} \quad\text{against}\quad n\, e^{-\text{shift}^2} = ${live(theory, { digits: 4 })}`}
        </Equation>
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={build} />
      </div>
    </FigureFrame>
  )
}
