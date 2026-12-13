/**
 * Bayesian online changepoint detection, one observation at a time (omai-engine/dynamics/filtering
 * `bocpdAlgorithm`, `constantHazard`, `mapChangepoints`, `segmentOps`), on series from omai-engine/datasets
 * `changepointSeries` or the coal-mining disaster counts.
 */
import { useCallback, useEffect, useMemo, useRef } from 'react'
import { generate } from 'omai-engine/data'
import { changepointSeries, coalMiningCounts } from 'omai-engine/datasets'
import {
  bocpdAlgorithm,
  constantHazard,
  mapChangepoints,
  segmentOps,
  type BocpdHistory,
  type BocpdHypothesis,
  type ConjugateModel,
} from 'omai-engine/dynamics/filtering'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, heatmap, lines, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'

const f3 = (v: number) => formatNumber(Number(v.toPrecision(3)))

// ── The data ─────────────────────────────────────────────────────────────────────────────────────────────────────────

type DataKey = 'mean' | 'variance' | 'rate' | 'ar' | 'trend' | 'coal'
const DATA_OPTIONS: { value: DataKey; label: string }[] = [
  { value: 'mean', label: 'mean shifts' },
  { value: 'variance', label: 'variance shifts' },
  { value: 'rate', label: 'Poisson rate shifts (counts)' },
  { value: 'ar', label: 'AR(1) regimes' },
  { value: 'trend', label: 'trend breaks' },
  { value: 'coal', label: 'coal-mining disasters (1851–1962)' },
]
const COUNTS: readonly DataKey[] = ['rate', 'coal']
/** The shortest segment the generator draws. */
const MIN_SEGMENT = 5

type Series = { values: number[]; times: number[]; truth: number[] }
type DataKnobs = { n: number; meanGap: number; shift: number; noise: number; meanRate: number; seed: number }

/** A generated series (a new segment before each step with probability 1 / meanGap) or the coal-mining counts. */
function seriesOf(key: DataKey, p: DataKnobs): Series {
  if (key === 'coal') {
    const c = coalMiningCounts()
    const values = Array.from(toFlat(c.values))
    return { values, times: c.times ? Array.from(toFlat(c.times)) : values.map((_, i) => i), truth: [] }
  }
  const g = generate(changepointSeries, {
    knobs: {
      n: p.n,
      kind: key,
      hazard: 1 / p.meanGap,
      minSegment: MIN_SEGMENT,
      noise: p.noise,
      shift: p.shift,
      meanRate: p.meanRate,
    },
    key: keyFromPath(0, 'lab/bocpd', p.seed),
  })
  const values = Array.from(toFlat(g.data.values))
  return {
    values,
    times: g.data.times ? Array.from(toFlat(g.data.times)) : values.map((_, i) => i),
    truth: [...(g.truth.changepoints ?? [])],
  }
}

// ── The segment model and the hazard ─────────────────────────────────────────────────────────────────────────────────

type ModelKey = 'normal' | 'variance' | 'normalGamma' | 'poisson' | 'ar' | 'trend'
const MODEL_OPTIONS: { value: ModelKey; label: string }[] = [
  { value: 'normal', label: 'mean: normal, known sd' },
  { value: 'variance', label: 'variance: normal, known mean' },
  { value: 'normalGamma', label: 'mean and variance: normal–gamma' },
  { value: 'poisson', label: 'rate: Poisson–gamma (counts only)' },
  { value: 'ar', label: 'AR(1) coefficient, known noise' },
  { value: 'trend', label: 'linear trend, known noise' },
]
const NATURAL: Record<DataKey, ModelKey> = {
  mean: 'normal',
  variance: 'variance',
  rate: 'poisson',
  ar: 'ar',
  trend: 'trend',
  coal: 'poisson',
}
type ModelKnobs = {
  priorMean: number
  priorStd: number
  sigma: number
  knownMean: number
  kappa: number
  alpha: number
  beta: number
  shape: number
  rate: number
  coefStd: number
  interceptStd: number
  slopeStd: number
}

/** The conjugate segment model of a choice and its prior's knobs. */
function conjugate(key: ModelKey, p: ModelKnobs): ConjugateModel {
  switch (key) {
    case 'normal':
      return { kind: 'normal-known-variance', sigma: p.sigma, priorMean: p.priorMean, priorStd: p.priorStd }
    case 'variance':
      return { kind: 'normal-known-mean', mean: p.knownMean, alpha: p.alpha, beta: p.beta }
    case 'normalGamma':
      return { kind: 'normal-gamma', mu0: p.priorMean, kappa0: p.kappa, alpha0: p.alpha, beta0: p.beta }
    case 'poisson':
      return { kind: 'poisson-gamma', shape: p.shape, rate: p.rate }
    case 'ar':
      return { kind: 'ar1-known-noise', sigma: p.sigma, priorStd: p.coefStd }
    case 'trend':
      return {
        kind: 'trend-known-noise',
        sigma: p.sigma,
        priorMean: p.priorMean,
        interceptStd: p.interceptStd,
        slopeStd: p.slopeStd,
      }
  }
}

/** The run-length heatmap's floor: probabilities below 10⁻⁶ share the lightest colour. */
const FLOOR = -6
/** Hypotheses below e^THRESHOLD of the total are dropped, far under the heatmap's floor. */
const THRESHOLD = Math.log(1e-9)

type Run = {
  /** The hypotheses before observation k (after k observations), k = 0 … N. */
  hyps: (readonly BocpdHypothesis[])[]
  history: BocpdHistory
}

/** The whole run, one state per observation: 400 observations take a few milliseconds. */
function runBocpd(y: readonly number[], model: ConjugateModel, lambda: number): Run {
  const alg = bocpdAlgorithm(y, model, constantHazard(lambda), { threshold: THRESHOLD })
  const hyps: (readonly BocpdHypothesis[])[] = []
  let history: BocpdHistory | undefined
  for (const { state } of iterate(alg, { maxSteps: y.length })) {
    hyps.push(state.hyps)
    history = state.history
  }
  if (!history) throw new Error('bocpd: no state')
  return { hyps, history }
}

const verticals = (at: readonly number[], [lo, hi]: readonly [number, number]) => ({
  x: at.flatMap((c) => [c, c, Number.NaN]),
  y: at.flatMap(() => [lo, hi, Number.NaN]),
})

export function BocpdShowcase() {
  const tk = useTokens()
  const { values: v, set } = useParams({
    data: 'mean' as DataKey,
    n: 250,
    meanGap: 60,
    shift: 3,
    noise: 1,
    meanRate: 5,
    seed: 1,
    model: 'normal' as ModelKey,
    priorMean: 0,
    priorStd: 3,
    sigma: 1,
    knownMean: 0,
    kappa: 0.1,
    alpha: 1,
    beta: 1,
    shape: 1,
    rate: 0.5,
    coefStd: 1,
    interceptStd: 3,
    slopeStd: 0.1,
    lambda: 100,
  })
  const counts = COUNTS.includes(v.data)

  // A change of dataset brings its natural model and starts again; the reader can then pick any model that fits the
  // data's type (the Poisson model only for counts).
  const lastData = useRef(v.data)
  useEffect(() => {
    if (lastData.current !== v.data) {
      lastData.current = v.data
      set({ model: NATURAL[v.data] })
    } else if (v.model === 'poisson' && !counts) set({ model: NATURAL[v.data] })
  }, [v.data, v.model, counts, set])

  const ds = useMemo(
    () =>
      seriesOf(v.data, {
        n: v.n,
        meanGap: v.meanGap,
        shift: v.shift,
        noise: v.noise,
        meanRate: v.meanRate,
        seed: v.seed,
      }),
    [v.data, v.n, v.meanGap, v.shift, v.noise, v.meanRate, v.seed],
  )
  const { values, times, truth } = ds
  const N = values.length
  const model = useMemo(
    () =>
      conjugate(v.model, {
        priorMean: v.priorMean,
        priorStd: v.priorStd,
        sigma: v.sigma,
        knownMean: v.knownMean,
        kappa: v.kappa,
        alpha: v.alpha,
        beta: v.beta,
        shape: v.shape,
        rate: v.rate,
        coefStd: v.coefStd,
        interceptStd: v.interceptStd,
        slopeStd: v.slopeStd,
      }),
    [
      v.model,
      v.priorMean,
      v.priorStd,
      v.sigma,
      v.knownMean,
      v.kappa,
      v.alpha,
      v.beta,
      v.shape,
      v.rate,
      v.coefStd,
      v.interceptStd,
      v.slopeStd,
    ],
  )
  const ops = useMemo(() => segmentOps(model), [model])
  // A new model or λ reruns the whole filter; the player keeps its place.
  const run = useMemo(() => runBocpd(values, model, v.lambda), [values, model, v.lambda])

  // ── Playback: frame k has fed k observations ──
  const pb = usePlayback(N + 1, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [ds, pause, seek])
  const at = Math.min(pb.frame, N)
  const history = run.history

  // ── The run-length posterior: log₁₀ rows for r = 1 … rMax, columns filled up to the current step ──
  // Held run-length axis: 1.6 × the longest true segment (room for a missed change), or every run length without truth.
  const rMax = useMemo(() => {
    if (!truth.length) return N
    const cuts = [0, ...truth, N]
    const longest = Math.max(...cuts.slice(1).map((c, i) => c - (cuts[i] ?? 0)))
    return Math.min(N, Math.ceil(1.6 * longest))
  }, [truth, N])
  const logRows = useMemo(
    () =>
      history.runLength.map((row) =>
        Array.from({ length: rMax }, (_, k) => {
          const p = row[k + 1] ?? 0
          return p > 0 ? Math.max(FLOOR, Math.log10(p)) : FLOOR
        }),
      ),
    [history, rMax],
  )
  const runLengths = useMemo(() => Array.from({ length: rMax }, (_, k) => k + 1), [rMax])
  const grid = useMemo(
    () =>
      runLengths.map((_, k) => Array.from({ length: N }, (_, t) => (t < at ? (logRows[t]?.[k] ?? FLOOR) : Number.NaN))),
    [logRows, runLengths, at, N],
  )
  const row = at > 0 ? history.runLength[at - 1] : undefined
  const column = useMemo(
    () => ({ x: runLengths.map((r) => (row ? (row[r] ?? 0) : r === 1 ? 1 : 0)), y: runLengths }),
    [row, runLengths],
  )
  const maps = history.mapRunLength

  // Changepoints read off the MAP run lengths: those the posterior had committed to by the current step.
  const detectedAll = useMemo(() => mapChangepoints(history), [history])
  const detected = detectedAll.filter((c) => c.detectedAt < at)

  // ── The series so far, with the true (dashed) and detected (solid) changepoints ──
  const yRange = useMemo<[number, number]>(() => {
    const lo = Math.min(...values)
    const hi = Math.max(...values)
    const pad = 0.08 * (hi - lo || 1)
    return [counts ? 0 : lo - pad, hi + pad]
  }, [values, counts])
  const xRange: [number, number] = [times[0] ?? 0, times[N - 1] ?? 1]

  // ── The one-step predictive p(xₜ₊₁ | x₁:ₜ): the mixture over run lengths, drawn sideways on the value axis ──
  const next = at < N ? values[at] : undefined
  const predictive = useMemo(() => {
    const hyps = run.hyps[at] ?? []
    const input = { t: at, prev: at > 0 ? (values[at - 1] ?? 0) : 0 }
    const [lo, hi] = yRange
    const levels = counts
      ? Array.from({ length: Math.ceil(hi) + 1 }, (_, k) => k)
      : Array.from({ length: 161 }, (_, k) => lo + ((hi - lo) * k) / 160)
    const dens = levels.map((y) => hyps.reduce((a, h) => a + Math.exp(h.logp + ops.logPredictive(h, y, input)), 0))
    let mean = 0
    let second = 0
    for (const h of hyps) {
      const w = Math.exp(h.logp)
      const m = ops.predictiveMean(h, input)
      mean += w * m
      second += w * (ops.predictiveVariance(h, input) + m * m)
    }
    return { levels, dens, peak: Math.max(...dens), mean, sd: Math.sqrt(Math.max(0, second - mean * mean)) }
  }, [run, at, values, ops, yRange, counts])
  const densityRange = useHeldRange([0, 1.1 * predictive.peak || 1], `${v.data}-${v.model}`)

  const prevMap = at > 1 ? (maps[at - 2] ?? 0) : 0
  const grows = row ? (row[prevMap + 1] ?? 0) : 1
  const recent = row ? Array.from(row.slice(1, 6)).reduce((a, b) => a + b, 0) : 1

  // ── The time cursor: the last observation fed in; dragging it on either time chart moves the player ──
  const cursor = at > 0 ? (times[at - 1] ?? 0) : (times[0] ?? 0)
  const seekTo = (x: number) => {
    // The number of observations at or before x: the cursor sits on the latest one fed.
    let k = 0
    while (k < N && (times[k] ?? 0) <= x) k++
    pause()
    seek(k)
  }
  const cursorLine = (
    <DraggableLine axis="x" value={cursor} onChange={seekTo} min={xRange[0]} max={xRange[1]} label="t" />
  )
  const timeAxis = { label: v.data === 'coal' ? 'year' : 'time', limits: xRange }
  const truthTimes = useMemo(() => truth.map((c) => times[c] ?? 0), [truth, times])

  const buildSeries = useCallback(
    (fig: Figure) => {
      const from = Math.max(at - 1, 0)
      const curves: Curve[] = [
        { name: 'to come', x: times.slice(from), y: values.slice(from), colour: tk.muted, width: 1 },
        { name: 'series xₜ', x: times.slice(0, at), y: values.slice(0, at), colour: slot(tk, 0), markers: counts },
        { name: 'true changepoints', ...verticals(truthTimes, yRange), colour: tk.fg, dash: 'dashed', width: 1.2 },
        {
          name: 'detected changepoints',
          ...verticals(
            detected.map((c) => times[c.index] ?? 0),
            yRange,
          ),
          colour: slot(tk, 1),
        },
      ]
      return cartesian([lines(curves)], { figure: fig, x: timeAxis, y: { label: 'xₜ', limits: yRange } })
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps -- timeAxis is made of xRange and the dataset key
    [times, values, at, counts, truthTimes, detected.length, yRange, tk, xRange[0], xRange[1], v.data],
  )

  const buildPredictive = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = counts
        ? [
            {
              name: 'predictive',
              x: predictive.levels.flatMap((_, k) => [0, predictive.dens[k] ?? 0, Number.NaN]),
              y: predictive.levels.flatMap((l) => [l, l, Number.NaN]),
              colour: slot(tk, 2),
              width: 4,
            },
          ]
        : [{ name: 'predictive', x: predictive.dens, y: predictive.levels, colour: slot(tk, 2) }]
      if (next !== undefined && Number.isFinite(next))
        curves.push({
          name: 'next',
          x: [0, densityRange[1]],
          y: [next, next],
          colour: tk.fg,
          dash: 'dashed',
          width: 1.2,
        })
      return cartesian([lines(curves)], {
        figure: fig,
        legend: false,
        x: { label: 'density', limits: densityRange },
        y: { label: 'xₜ₊₁', limits: yRange },
      })
    },
    [predictive, next, densityRange, yRange, counts, tk],
  )

  const runLayer = useMemo(
    () =>
      heatmap(grid, {
        x: times,
        y: runLengths,
        smooth: 'cells',
        ramp: 'blues',
        range: [FLOOR, 0],
        colourBar: false,
        label: 'log₁₀ p(rₜ | x₁:ₜ)',
      }),
    [grid, times, runLengths],
  )
  const buildRuns = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          runLayer,
          lines([
            { name: 'MAP run length', x: times.slice(0, at), y: maps.slice(0, at), colour: slot(tk, 1) },
            {
              name: 'true changepoints',
              ...verticals(truthTimes, [0, rMax]),
              colour: tk.fg,
              dash: 'dashed',
              width: 1.2,
            },
          ]),
        ],
        { figure: fig, x: timeAxis, y: { label: 'run length rₜ', limits: [0, rMax] } },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- timeAxis is made of xRange and the dataset key
    [runLayer, times, maps, at, truthTimes, rMax, tk, xRange[0], xRange[1], v.data],
  )
  const buildColumn = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'p(rₜ | x₁:ₜ)', ...column, colour: slot(tk, 1) }])], {
        figure: fig,
        legend: false,
        x: { label: 'p(rₜ | x₁:ₜ) now', limits: [0, 1] },
        y: { label: 'run length rₜ', limits: [0, rMax] },
      }),
    [column, rMax, tk],
  )

  const step = at === 0 ? '0' : `${at} of ${N}${v.data === 'coal' ? ` (${times[at - 1]})` : ''}`
  const num = (key: keyof typeof v, label: string, min: number, max: number, stepSize: number, integer = false) => (
    <NumberField
      key={key}
      label={label}
      value={v[key] as number}
      onChange={(x) => set({ [key]: x })}
      min={min}
      max={max}
      step={stepSize}
      {...(integer ? { integer: true } : {})}
    />
  )
  const dataFields = {
    mean: [num('shift', 'spread of segment means', 0.5, 10, 0.1), num('noise', 'noise sd', 0.2, 3, 0.05)],
    variance: [],
    rate: [num('meanRate', 'mean of segment rates', 0.5, 30, 0.5)],
    ar: [num('noise', 'innovation sd', 0.2, 3, 0.05)],
    trend: [num('noise', 'noise sd', 0.2, 3, 0.05)],
    coal: [],
  }[v.data]
  const modelFields = {
    normal: [
      num('priorMean', 'prior mean μ₀', -10, 10, 0.1),
      num('priorStd', 'prior sd of the mean σ₀', 0.5, 10, 0.1),
      num('sigma', 'noise sd σ', 0.1, 3, 0.05),
    ],
    variance: [
      num('knownMean', 'known mean', -10, 10, 0.1),
      num('alpha', 'variance shape α', 0.5, 10, 0.1),
      num('beta', 'variance scale β', 0.1, 10, 0.1),
    ],
    normalGamma: [
      num('priorMean', 'prior mean μ₀', -10, 10, 0.1),
      num('kappa', 'prior strength κ₀', 0.01, 5, 0.01),
      num('alpha', 'precision shape α₀', 0.5, 10, 0.1),
      num('beta', 'precision rate β₀', 0.1, 10, 0.1),
    ],
    poisson: [num('shape', 'rate prior shape', 0.2, 10, 0.1), num('rate', 'rate prior rate', 0.05, 5, 0.05)],
    ar: [num('coefStd', 'coefficient prior sd', 0.1, 3, 0.05), num('sigma', 'innovation sd σ', 0.1, 3, 0.05)],
    trend: [
      num('priorMean', 'prior mean of the intercept', -10, 10, 0.1),
      num('interceptStd', 'intercept prior sd', 0.1, 10, 0.1),
      num('slopeStd', 'slope prior sd', 0.001, 1, 0.005),
      num('sigma', 'noise sd σ', 0.1, 3, 0.05),
    ],
  }[v.model]
  const models = MODEL_OPTIONS.filter((o) => counts || o.value !== 'poisson')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Bayesian online changepoint detection, one observation at a time"
      purpose="Each new observation either extends the current run or starts a new one; the run-length posterior keeps every hypothesis, so a change shows as mass falling back to short runs and a new diagonal ridge."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={3}>
            <Select label="dataset" value={v.data} options={DATA_OPTIONS} onChange={(x: DataKey) => set({ data: x })} />
            {v.data !== 'coal' && [
              num('n', 'length n', 100, 400, 10, true),
              num('meanGap', 'mean gap between changes', 20, 150, 5),
              ...dataFields,
              num('seed', 'seed', 1, 40, 1, true),
            ]}
          </ControlPanel>
          <ControlPanel title="2 · model and hazard" columns={3}>
            <Select
              label="predictive model"
              value={v.model}
              options={models}
              onChange={(x: ModelKey) => set({ model: x })}
            />
            {modelFields}
            {num('lambda', 'hazard: mean gap λ (H = 1/λ)', 10, 400, 5)}
          </ControlPanel>
          <div className="w-full">
            <Player controller={pb} stamp={(p) => `3 · feed observations: ${p === 0 ? 'none yet' : `t = ${p}`}`} />
          </div>
        </div>
      }
      readouts={[
        { label: 'observations t', value: step },
        { label: 'xₜ', value: at > 0 ? f3(values[at - 1] ?? 0) : '—' },
        { label: 'MAP run length r̂ₜ', value: at > 0 ? (maps[at - 1] ?? 0) : 0 },
        { label: 'growth: P(rₜ = r̂ₜ₋₁ + 1)', value: f3(grows) },
        { label: 'recent start: P(rₜ ≤ 5)', value: f3(recent) },
        { label: 'forecast mean ± sd', value: `${f3(predictive.mean)} ± ${f3(predictive.sd)}` },
        { label: 'log p(xₜ | x₁:ₜ₋₁)', value: at > 0 ? f3(history.logPredictive[at - 1] ?? Number.NaN) : '—' },
        {
          label: 'changepoints detected / true',
          value: `${detected.length} / ${truth.filter((c) => c < at).length}`,
        },
      ]}
      caption={`Press play to feed the observations one at a time; the axes hold the whole series, so the picture fills in. Drag the time cursor t on the series or on the run-length posterior to jump to that observation: both time charts, the predictive density and the current run-length column follow. Top left: the series so far (the rest faint), with every true changepoint dashed in ink and the changepoints the posterior has committed to solid (the start of the MAP run, once its probability reaches one half). Top right: the one-step predictive density of the next observation, a mixture over run lengths weighted by their posterior, drawn on the series' value axis; the dashed line is the value that actually comes next. Bottom: the run-length posterior p(rₜ | x₁:ₜ) on a log₁₀ scale (darkest at 1, lightest at 10⁻⁶ and below), one column per observation, with the MAP run length and the true changepoints dashed; beside it the current column on a linear scale. The run-length axis is held at 1.6 times the longest true segment (all run lengths for real data); mass above it is not drawn. rₜ counts the observations of the current segment up to and including xₜ, so rₜ = 1 says a segment began at xₜ, and "P(rₜ ≤ 5)" is the probability that the current segment began in the last five steps. Changing the model or λ reruns the filter; the player keeps its place.`}
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid w-full grid-cols-[4fr_1fr] gap-2">
          <ResponsiveChart className="min-w-0" aspect={3} build={buildSeries} overlay={cursorLine} />
          <ResponsiveChart className="min-w-0" aspect={0.75} build={buildPredictive} />
        </div>
        <div className="grid w-full grid-cols-[4fr_1fr] gap-2">
          <ResponsiveChart className="min-w-0" aspect={2.4} build={buildRuns} overlay={cursorLine} />
          <ResponsiveChart className="min-w-0" aspect={0.6} build={buildColumn} />
        </div>
      </div>
    </FigureFrame>
  )
}
