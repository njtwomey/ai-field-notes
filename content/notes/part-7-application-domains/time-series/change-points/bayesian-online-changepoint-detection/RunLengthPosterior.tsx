import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { cartesian, heatmap, type Layer, lines, points } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import {
  Backdrop,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useOverlay,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import {
  autoregressionOps,
  backtrackChangepoints,
  conjugateOps,
  filterStart,
  filterStep,
  forecast as forecastOf,
  predictiveDensity,
  runLengthMass,
  runLengthRow,
  type FilterState,
  type SegmentOps,
} from '../_shared/bocpd'
import { COUNTS, DATA_OPTIONS, makeSeries, type DataKey } from '../_shared/series'

// The filter and the autoregressive segment model are composed in ../_shared/bocpd.ts from omai-engine's segment
// models (gap DY-4); the series come from ../_shared/series.ts.

const f3 = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

// ── Row 2: the segment model and the hazard ─────────────────────────────────────────────────────────────────────────

type ModelKey = 'normal' | 'normalGamma' | 'poisson' | 'ar'
const MODEL_OPTIONS: { value: ModelKey; label: string }[] = [
  { value: 'normal', label: 'normal, known sd' },
  { value: 'normalGamma', label: 'normal–gamma' },
  { value: 'poisson', label: 'Poisson–gamma (counts only)' },
  { value: 'ar', label: 'autoregression' },
]
const NATURAL: Record<DataKey, ModelKey> = {
  mean: 'normal',
  variance: 'normalGamma',
  poisson: 'poisson',
  ar: 'ar',
  coal: 'poisson',
}

const DEFAULTS = {
  dataset: 'mean' as DataKey,
  n: 250,
  meanGap: 60,
  seed: 1,
  jump: 3,
  noiseSd: 1,
  sdRatio: 2.5,
  rateRatio: 2,
  arSd: 1,
  model: 'normal' as ModelKey,
  mu0: 0,
  priorSd: 3,
  sigma: 1,
  ngMean: 0,
  kappa: 0.1,
  alpha: 1,
  beta: 1,
  shape: 1,
  rate: 0.5,
  order: 1,
  priorScale: 1,
  arAlpha: 1,
  arBeta: 1,
  lambda: 100,
}
type Params = typeof DEFAULTS

/** The segment model: omai-engine's conjugate models, or the autoregression on the series' last p values. */
function segmentModel(p: Params, values: readonly number[]): SegmentOps {
  switch (p.model) {
    case 'normal':
      return conjugateOps({ kind: 'normal-known-variance', sigma: p.sigma, priorMean: p.mu0, priorStd: p.priorSd })
    case 'normalGamma':
      return conjugateOps({ kind: 'normal-gamma', mu0: p.ngMean, kappa0: p.kappa, alpha0: p.alpha, beta0: p.beta })
    case 'poisson':
      return conjugateOps({ kind: 'poisson-gamma', shape: p.shape, rate: p.rate })
    case 'ar':
      return autoregressionOps(values, { order: p.order, priorScale: p.priorScale, alpha: p.arAlpha, beta: p.arBeta })
  }
}

/** The run-length heatmap's floor: probabilities below 10⁻⁶ share the lightest colour. */
const FLOOR = -6

/** A press anywhere on a time plot moves the cursor to the time under the pointer. */
function PickTime({ onPick }: { onPick: (x: number) => void }) {
  const { dataOf } = useOverlay()
  return <Backdrop onPointerDown={(e) => onPick(dataOf(e)[0])} cursor="pointer" />
}

/** An axis range that only grows, and starts again when `key` changes. */
function useHeldRange(fit: Range, key = ''): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** Vertical rules at each x from lo to hi, as one curve broken by NaN. */
const verticals = (at: readonly number[], [lo, hi]: readonly [number, number]) => ({
  x: at.flatMap((c) => [c, c, Number.NaN]),
  y: at.flatMap(() => [lo, hi, Number.NaN]),
})

export function RunLengthPosterior() {
  const tk = useTokens()
  const { values: p, set } = useParams(DEFAULTS)
  const counts = COUNTS.includes(p.dataset)

  const dataKey = [p.dataset, p.n, p.meanGap, p.seed, p.jump, p.noiseSd, p.sdRatio, p.rateRatio, p.arSd].join()
  const ds = useMemo(() => makeSeries(p), [dataKey]) // eslint-disable-line react-hooks/exhaustive-deps
  const { values, times, truth } = ds

  const order = p.model === 'ar' ? p.order : 0
  // Observation i is x[i + order]: an autoregression needs p lags before its first observation.
  const obs = useMemo(() => values.slice(order), [values, order])
  const modelKey = [p.model, p.mu0, p.priorSd, p.sigma, p.ngMean, p.kappa, p.alpha, p.beta, p.shape, p.rate]
    .concat([p.order, p.priorScale, p.arAlpha, p.arBeta])
    .join()
  const model = useMemo(() => segmentModel(p, values), [modelKey, values]) // eslint-disable-line react-hooks/exhaustive-deps
  // The filter's inputs: a new model, series or hazard starts the filter again.
  const filter = useMemo(
    () => ({ model, obs, options: { hazard: 1 / p.lambda, threshold: 1e-4, maxRuns: 100 } }),
    [model, obs, p.lambda],
  )
  const N = obs.length

  // ── Playback: extend the trace as the player advances; a new model or hazard retraces to the current position ──
  const playback = usePlayback(N + 1, { fps: 15 })
  const { seek: seekFrame } = playback
  // A change of dataset brings its natural model and starts again; the reader can then pick any model that fits the
  // data's type (the Poisson model only for counts).
  const lastData = useRef(p.dataset)
  useEffect(() => {
    if (lastData.current !== p.dataset) {
      lastData.current = p.dataset
      set({ model: NATURAL[p.dataset] })
      seekFrame(0)
    } else if (p.model === 'poisson' && !counts) set({ model: NATURAL[p.dataset] })
  }, [p.dataset, p.model, counts, set, seekFrame])

  const at = Math.min(playback.frame, N)
  // Every state so far (index t: after t observations), extended as the player advances.
  const cache = useRef<{ filter: typeof filter; states: FilterState[] } | null>(null)
  const computed = useMemo(() => {
    if (cache.current?.filter !== filter) cache.current = { filter, states: [filterStart(filter.model)] }
    const st = cache.current.states
    for (let t = st.length - 1; t < at; t++)
      st.push(filterStep(filter.model, st[t], filter.obs[t], filter.obs[t - 1] ?? 0, filter.options))
    return st.slice()
  }, [filter, at])
  const bstate = computed[at]
  const states = computed.slice(1, at + 1)

  // ── The run-length posterior: rows appended as the trace grows, held on the full n × n grid ──
  const rowsCache = useRef<{ filter: typeof filter; rows: number[][] } | null>(null)
  const rows = useMemo(() => {
    if (rowsCache.current?.filter !== filter) rowsCache.current = { filter, rows: [] }
    const rows = rowsCache.current.rows
    for (let t = rows.length; t < computed.length - 1; t++)
      rows.push(
        Array.from(runLengthRow(computed[t + 1], N + 1), (q) => (q > 0 ? Math.max(FLOOR, Math.log10(q)) : FLOOR)),
      )
    return rows
  }, [filter, computed, N])
  const obsTimes = useMemo(() => obs.map((_, i) => times[i + order]), [obs, times, order])
  // Held run-length axis: 1.6 × the longest true segment (room for a missed change), or every run length without truth.
  const rMax = useMemo(() => {
    if (!truth.length) return N
    const cuts = [0, ...truth, values.length]
    const longest = Math.max(...cuts.slice(1).map((c, i) => c - cuts[i]))
    return Math.min(N, Math.ceil(1.6 * longest))
  }, [truth, values, N])
  const surface = useMemo(() => {
    const z: number[][] = Array.from({ length: rMax + 1 }, () => new Array<number>(N).fill(Number.NaN))
    for (let t = 0; t < at; t++) for (let r = 0; r <= rMax; r++) z[r][t] = rows[t][r]
    return heatmap(z, {
      x: obsTimes,
      y: Array.from({ length: rMax + 1 }, (_, r) => r),
      smooth: 'cells',
      ramp: palette.sequential,
      range: [FLOOR, 0],
      colourBar: false,
      label: 'log₁₀ p(rₜ | x₁:ₜ)',
    })
  }, [rows, at, N, obsTimes, rMax])

  const column = useMemo(() => {
    const q = at > 0 ? runLengthRow(bstate, N + 1) : Float64Array.from({ length: N + 1 }, (_, r) => (r === 0 ? 1 : 0))
    return { x: Array.from(q), y: Array.from(q, (_, r) => r) }
  }, [bstate, at, N])
  const maps = states.map((s) => s.map)
  const mapsKey = maps.join(',')
  const detected = useMemo(() => backtrackChangepoints(maps), [mapsKey]) // eslint-disable-line react-hooks/exhaustive-deps
  const mapPath = useMemo(
    () => ({ x: obsTimes.slice(0, at), y: maps }),
    [obsTimes, at, mapsKey], // eslint-disable-line react-hooks/exhaustive-deps
  )

  // ── The series so far, with the true (dashed) and detected (solid) changepoints ──
  const yRange = useMemo<[number, number]>(() => {
    const lo = Math.min(...values)
    const hi = Math.max(...values)
    const pad = 0.08 * (hi - lo || 1)
    return [counts ? 0 : lo - pad, hi + pad]
  }, [values, counts])
  const xRange: [number, number] = [times[0], times[times.length - 1]]
  const series = useMemo(() => {
    const seen = values.slice(0, at + order)
    const from = Math.max(seen.length - 1, 0)
    return {
      // The observations still to come, faint, so the reader sees what the filter is about to meet.
      ahead: { x: times.slice(from), y: values.slice(from) },
      seen: { x: times.slice(0, seen.length), y: seen },
      // Every true change from the start, so the reader can watch the filter approach each one.
      truth: verticals(
        truth.map((c) => times[c]),
        yRange,
      ),
      detected: verticals(
        detected.map((c) => obsTimes[c]),
        yRange,
      ),
    }
  }, [values, times, at, order, truth, detected, obsTimes, yRange])

  // The same true changes on the run-length posterior: a detected change starts a new diagonal ridge from r = 0 there.
  const truthOnRuns = useMemo(
    () =>
      verticals(
        truth.map((c) => times[c]),
        [0, rMax],
      ),
    [truth, times, rMax],
  )

  // ── The time cursor: the last observation fed in; dragging it on either time plot moves the player ──
  const cursor = at > 0 ? obsTimes[at - 1] : obsTimes[0]
  const seekTo = (x: number) => {
    // The number of observations at or before x: the cursor sits on the latest one fed.
    let k = 0
    while (k < N && obsTimes[k] <= x) k++
    seekFrame(k)
  }

  // ── The one-step predictive p(xₜ₊₁ | x₁:ₜ), drawn sideways on the series' value axis ──
  // The value that comes next (none after the last observation), and the one before it.
  const nextValue = at < N ? obs[at] : Number.NaN
  const prevValue = at > 0 ? obs[at - 1] : 0
  const predictive = useMemo(() => {
    const [lo, hi] = yRange
    const levels = counts
      ? Array.from({ length: Math.ceil(hi) + 1 }, (_, k) => k)
      : Array.from({ length: 161 }, (_, k) => lo + ((hi - lo) * k) / 160)
    const dens = predictiveDensity(model, bstate, levels, prevValue)
    const peak = Math.max(...dens)
    return {
      levels,
      dens,
      peak,
      next: Number.isFinite(nextValue) ? { x: [0, peak * 1.05], y: [nextValue, nextValue] } : null,
    }
  }, [model, bstate, nextValue, prevValue, yRange, counts])
  const densityRange = useHeldRange(niceRange([0, Math.max(predictive.peak * 1.05, 1e-6)]), `${p.dataset}-${p.model}`)

  const forecast = at > 0 ? forecastOf(model, bstate, prevValue) : null
  const prevMap = at > 1 ? states[at - 2].map : 0
  const grows = at > 0 ? runLengthMass(bstate, prevMap + 1, prevMap + 2) : 1
  const recent = at > 0 ? runLengthMass(bstate, 0, 6) : 1
  const timeLabel = p.dataset === 'coal' ? 'year' : 'time'
  const tText = at === 0 ? '0' : `${at} of ${N}${p.dataset === 'coal' ? ` (${obsTimes[at - 1]})` : ''}`

  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'to come', ...series.ahead, colour: tk.muted, width: 1, opacity: 0.45 },
            { name: 'series xₜ', ...series.seen, colour: tk.tab0, width: 2 },
            { name: 'true changepoints', ...series.truth, colour: tk.fg, width: 1.5, dash: 'dashed' },
            { name: 'detected changepoints', ...series.detected, colour: tk.tab1, width: 2 },
          ]),
          ...(counts && series.seen.x.length > 0 ? [points([{ ...series.seen, colour: tk.tab0, size: 5 }])] : []),
        ],
        { figure: fig, x: { label: timeLabel, limits: xRange }, y: { label: 'xₜ', limits: yRange } },
      ),
    [series, counts, timeLabel, xRange[0], xRange[1], yRange, tk], // eslint-disable-line react-hooks/exhaustive-deps
  )
  const buildPredictive = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        counts
          ? // Sideways bars: one thick horizontal stroke per count.
            lines([
              {
                name: 'predictive',
                x: predictive.levels.flatMap((_, k) => [0, predictive.dens[k], Number.NaN]),
                y: predictive.levels.flatMap((v) => [v, v, Number.NaN]),
                colour: tk.tab2,
                width: 5,
              },
            ])
          : lines([{ name: 'predictive', x: predictive.dens, y: predictive.levels, colour: tk.tab2, width: 2 }]),
      ]
      if (predictive.next)
        layers.push(lines([{ name: 'next', ...predictive.next, colour: tk.fg, width: 1.5, dash: 'dashed' }]))
      return cartesian(layers, {
        figure: fig,
        x: { label: 'density', limits: densityRange },
        y: { label: 'xₜ', limits: yRange },
      })
    },
    [predictive, counts, densityRange, yRange, tk],
  )
  const buildRuns = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines([
            { name: 'MAP run length', ...mapPath, colour: tk.tab1, width: 2 },
            { name: 'true changepoints', ...truthOnRuns, colour: tk.fg, width: 1.5, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: timeLabel, limits: xRange }, y: { label: 'run length rₜ', limits: [0, rMax] } },
      ),
    [surface, mapPath, truthOnRuns, timeLabel, xRange[0], xRange[1], rMax, tk], // eslint-disable-line react-hooks/exhaustive-deps
  )
  const buildColumn = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ x: column.x, y: column.y, colour: tk.tab1, width: 2 }])], {
        figure: fig,
        x: { label: 'p(rₜ | x₁:ₜ) now', limits: [0, 1] },
        y: { label: 'run length rₜ', limits: [0, rMax] },
      }),
    [column, rMax, tk],
  )
  const timeTools = (
    <>
      <PickTime onPick={seekTo} />
      <DraggableLine axis="x" value={cursor} onChange={seekTo} min={xRange[0]} max={xRange[1]} label="t" />
    </>
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bayesian online changepoint detection, one observation at a time"
      purpose="Each new observation either extends the current run or starts a new one; the run-length posterior keeps every hypothesis, so a change shows as mass falling back to r = 0 and a new diagonal ridge."
      playback={playback}
      controls={
        <>
          <Select label="dataset" value={p.dataset} options={DATA_OPTIONS} onChange={(v) => set({ dataset: v })} />
          {p.dataset !== 'coal' && (
            <>
              <NumberField
                label="length n"
                value={p.n}
                onChange={(v) => set({ n: v })}
                min={100}
                max={400}
                step={10}
                integer
              />
              <NumberField
                label="mean gap between changes"
                value={p.meanGap}
                onChange={(v) => set({ meanGap: v })}
                min={20}
                max={150}
                step={5}
                integer
              />
            </>
          )}
          {p.dataset === 'mean' && (
            <>
              <NumberField
                label="spread of means"
                value={p.jump}
                onChange={(v) => set({ jump: v })}
                min={0.5}
                max={5}
                step={0.1}
              />
              <NumberField
                label="noise sd"
                value={p.noiseSd}
                onChange={(v) => set({ noiseSd: v })}
                min={0.2}
                max={2}
                step={0.05}
              />
            </>
          )}
          {p.dataset === 'variance' && (
            <NumberField
              label="least sd ratio"
              value={p.sdRatio}
              onChange={(v) => set({ sdRatio: v })}
              min={1.2}
              max={6}
              step={0.1}
            />
          )}
          {p.dataset === 'poisson' && (
            <NumberField
              label="least rate ratio"
              value={p.rateRatio}
              onChange={(v) => set({ rateRatio: v })}
              min={1.2}
              max={6}
              step={0.1}
            />
          )}
          {p.dataset === 'ar' && (
            <NumberField
              label="innovation sd"
              value={p.arSd}
              onChange={(v) => set({ arSd: v })}
              min={0.2}
              max={2}
              step={0.05}
            />
          )}
          {p.dataset !== 'coal' && (
            <NumberField
              label="seed"
              value={p.seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={40}
              step={1}
              integer
            />
          )}
          <Select
            label="predictive model"
            value={p.model}
            options={MODEL_OPTIONS.filter((o) => counts || o.value !== 'poisson')}
            onChange={(v) => set({ model: v })}
          />
          {p.model === 'normal' && (
            <>
              <NumberField
                label="prior mean μ₀"
                value={p.mu0}
                onChange={(v) => set({ mu0: v })}
                min={-5}
                max={5}
                step={0.1}
              />
              <NumberField
                label="prior sd of the mean σ₀"
                value={p.priorSd}
                onChange={(v) => set({ priorSd: v })}
                min={0.5}
                max={10}
                step={0.1}
              />
              <NumberField
                label="noise sd σ"
                value={p.sigma}
                onChange={(v) => set({ sigma: v })}
                min={0.1}
                max={3}
                step={0.05}
              />
            </>
          )}
          {p.model === 'normalGamma' && (
            <>
              <NumberField
                label="prior mean μ₀"
                value={p.ngMean}
                onChange={(v) => set({ ngMean: v })}
                min={-5}
                max={5}
                step={0.1}
              />
              <NumberField
                label="prior strength κ₀"
                value={p.kappa}
                onChange={(v) => set({ kappa: v })}
                min={0.01}
                max={5}
                step={0.01}
                log
              />
              <NumberField
                label="precision shape α₀"
                value={p.alpha}
                onChange={(v) => set({ alpha: v })}
                min={0.5}
                max={10}
                step={0.1}
              />
              <NumberField
                label="precision rate β₀"
                value={p.beta}
                onChange={(v) => set({ beta: v })}
                min={0.1}
                max={10}
                step={0.1}
              />
            </>
          )}
          {p.model === 'poisson' && (
            <>
              <NumberField
                label="rate prior shape"
                value={p.shape}
                onChange={(v) => set({ shape: v })}
                min={0.2}
                max={10}
                step={0.1}
              />
              <NumberField
                label="rate prior rate"
                value={p.rate}
                onChange={(v) => set({ rate: v })}
                min={0.05}
                max={5}
                step={0.05}
              />
            </>
          )}
          {p.model === 'ar' && (
            <>
              <NumberField
                label="order p"
                value={p.order}
                onChange={(v) => set({ order: v })}
                min={1}
                max={3}
                step={1}
                integer
              />
              <NumberField
                label="coefficient prior sd"
                value={p.priorScale}
                onChange={(v) => set({ priorScale: v })}
                min={0.1}
                max={3}
                step={0.1}
              />
              <NumberField
                label="noise shape α"
                value={p.arAlpha}
                onChange={(v) => set({ arAlpha: v })}
                min={0.5}
                max={10}
                step={0.1}
              />
              <NumberField
                label="noise scale β"
                value={p.arBeta}
                onChange={(v) => set({ arBeta: v })}
                min={0.1}
                max={10}
                step={0.1}
              />
            </>
          )}
          <NumberField
            label="hazard: mean gap λ (H = 1/λ)"
            value={p.lambda}
            onChange={(v) => set({ lambda: v })}
            min={10}
            max={400}
            step={5}
            ladder={[30, 100, 250]}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => (f === 0 ? 'none yet' : `t = ${f}`)} />
          </div>
        </>
      }
      readouts={[
        { label: 'observations t', value: tText },
        { label: 'xₜ', value: at > 0 ? f3(obs[at - 1]) : '—' },
        { label: 'MAP run length r̂ₜ', value: String(at > 0 ? bstate.map : 0) },
        { label: 'growth: P(rₜ = r̂ₜ₋₁ + 1)', value: f3(grows) },
        { label: 'changepoint: P(rₜ ≤ 5)', value: f3(recent) },
        {
          label: 'forecast mean ± sd',
          value: forecast ? `${f3(forecast.mean)} ± ${f3(Math.sqrt(forecast.variance))}` : '—',
        },
        { label: 'log p(xₜ | x₁:ₜ₋₁)', value: at > 0 ? f3(bstate.logPredictive) : '—' },
        {
          label: 'changepoints detected / true',
          value: `${detected.length} / ${truth.filter((c) => c < at + order).length}`,
        },
      ]}
      caption={`Press play to feed the observations one at a time; the axes hold the whole series, so the picture fills in. Drag the time cursor t on the series or on the run-length posterior (or press anywhere on either) to jump to that observation: both time plots, the predictive density and the current run-length column follow. Top left: the series so far (the rest faint), with every true changepoint dashed in ink and those read from the MAP run lengths (backtracked) solid. Top right: the one-step predictive density of the next observation, a mixture over run lengths weighted by their posterior, drawn on the series' value axis; the dashed line is the value that actually comes next. Bottom: the run-length posterior p(rₜ | x₁:ₜ) on a log₁₀ scale (darkest at 1, lightest at 10⁻⁶ and below), one column per observation, with the MAP run length and the true changepoints dashed; beside it the current column on a linear scale. The run-length axis is held at 1.6 times the longest true segment (all run lengths for real data); mass above it is not drawn. rₜ counts the observations in the current run, so r = 0 is a change just after xₜ, which with a constant hazard always has probability H = 1/λ; the readout "P(rₜ ≤ 5)" is the probability of a change in the last five steps. Changing the model or λ re-runs the filter up to the current step.`}
    >
      <div className="space-y-2">
        <div className="grid gap-2 md:grid-cols-[4fr_1fr]">
          <ResponsiveChart
            className="min-w-0"
            aspect={576 / 240}
            narrowAspect={1.6}
            build={buildSeries}
            overlay={timeTools}
          />
          <ResponsiveChart className="min-w-0" aspect={144 / 240} narrowAspect={1.6} build={buildPredictive} />
        </div>
        <div className="grid gap-2 md:grid-cols-[4fr_1fr]">
          <ResponsiveChart
            className="min-w-0"
            aspect={576 / 300}
            narrowAspect={1.3}
            build={buildRuns}
            overlay={timeTools}
          />
          <ResponsiveChart className="min-w-0" aspect={144 / 300} narrowAspect={1.6} build={buildColumn} />
        </div>
      </div>
    </FigureFrame>
  )
}

export { RunLengthPosterior as BocpdShowcase }
