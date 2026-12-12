/**
 * SDE specimens: clouds of sample paths with their Fokker–Planck density, and the strong and weak orders of three
 * schemes. Paths come from omai-engine's `sdeint` (Euler–Maruyama, Milstein, Platen's stochastic Runge–Kutta), the
 * density from `fokkerPlanck` (constant noise) or the closed-form log-normal law (geometric Brownian motion), and the
 * strong errors from `strongConvergence`.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { logNormal } from 'omai-engine/dists'
import { fokkerPlanck } from 'omai-engine/dynamics/pde'
import { foldIn, keyFromPath } from 'omai-engine/random'
import {
  brownianIncrements,
  coarsenIncrements,
  type Sde,
  type SdeMethod,
  sdeint,
  strongConvergence,
  timeGrid,
  valuesAt,
} from 'omai-engine/stochastic'
import { add, exp, mul, sub, sum, toFlat, type Value, zerosLike } from 'omai-engine/tensor'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

type ProcessName = 'double-well' | 'ou' | 'gbm'
type Process = {
  value: ProcessName
  label: string
  sde: Sde
  x0: number
  tEnd: number
  /** The drift and noise as scalar functions, for the Fokker–Planck density. */
  drift: (x: number) => number
  sigma: (x: number) => number
  range: [number, number]
  /** The exact law of X(t) when it has a closed form (geometric Brownian motion is log-normal). */
  law?: (t: number) => (x: readonly number[]) => number[]
}

/** A constant diffusion coefficient as a tensor of the state's shape. */
const constant = (c: number) => (_t: number, y: Value) => add(zerosLike(y), c)

const GBM_MU = 0.3
const GBM_SIGMA = 0.5

const PROCESSES: Process[] = [
  {
    value: 'double-well',
    label: 'double well dX = (X − X³) dt + 0.7 dW',
    sde: { drift: (_t, x) => sub(x, mul(x, mul(x, x))), diffusion: constant(0.7) },
    x0: 0.1,
    tEnd: 6,
    drift: (x) => x - x ** 3,
    sigma: () => 0.7,
    range: [-2.2, 2.2],
  },
  {
    value: 'ou',
    label: 'Ornstein–Uhlenbeck dX = −1.5X dt + 0.8 dW',
    sde: { drift: (_t, x) => mul(x, -1.5), diffusion: constant(0.8) },
    x0: 2,
    tEnd: 3,
    drift: (x) => -1.5 * x,
    sigma: () => 0.8,
    range: [-2, 2.8],
  },
  {
    value: 'gbm',
    label: 'geometric Brownian motion dX = 0.3X dt + 0.5X dW',
    sde: { drift: (_t, x) => mul(x, GBM_MU), diffusion: (_t, x) => mul(x, GBM_SIGMA) },
    x0: 1,
    tEnd: 2,
    drift: (x) => GBM_MU * x,
    sigma: (x) => GBM_SIGMA * Math.abs(x),
    range: [0, 6],
    // log X(t) ~ N(log x₀ + (μ − σ²/2) t, σ² t).
    law: (t) => (x) =>
      toFlat(
        logNormal((GBM_MU - GBM_SIGMA ** 2 / 2) * t, GBM_SIGMA * Math.sqrt(t)).prob(x.map((v) => Math.max(v, 1e-9))),
      ),
  },
]
const PROCESS_OPTIONS = PROCESSES.map(({ value, label }) => ({ value, label }))

const SCHEMES: { value: SdeMethod; label: string }[] = [
  { value: 'euler', label: 'Euler–Maruyama' },
  { value: 'milstein', label: 'Milstein' },
  { value: 'srk', label: 'stochastic Runge–Kutta' },
]

const BINS = 40
const DRAWN = 300
/** About this many kept times per path. */
const KEPT = 150

type Cloud = {
  /** The kept times. */
  t: number[]
  /** The paths' values at each kept time, one array of n per time. */
  rows: Float64Array[]
  /** The scheme's steps between kept times and the step size actually used. */
  substeps: number
  h: number
  n: number
}
const NO_CLOUD: Cloud = { t: [0], rows: [new Float64Array(0)], substeps: 1, h: 0, n: 0 }

/**
 * The paths of one scheme, in about twenty chunks so the page keeps drawing: each chunk is one `sdeint` call from the
 * last state, on its own key, with `substeps` scheme steps between kept times.
 */
function* simulate(proc: Process, method: SdeMethod, h: number, n: number): Generator<number, Cloud> {
  const steps = Math.max(1, Math.round(proc.tEnd / h))
  const substeps = Math.max(1, Math.round(steps / KEPT))
  const intervals = Math.ceil(steps / substeps)
  const grid = Array.from(timeGrid(proc.tEnd, intervals))
  const key = keyFromPath(0, 'path-cloud')
  const rows: Float64Array[] = [new Float64Array(n).fill(proc.x0)]
  let state: Value | number[] = new Array<number>(n).fill(proc.x0)
  const chunk = Math.max(1, Math.ceil(intervals / 20))
  for (let c = 0, i0 = 0; i0 < intervals; c++, i0 += chunk) {
    const i1 = Math.min(intervals, i0 + chunk)
    const p = sdeint(foldIn(key, c), proc.sde, state, grid.slice(i0, i1 + 1), { method, substeps })
    const flat = toFlat(p.values)
    const len = i1 - i0 + 1
    for (let j = 1; j < len; j++) rows.push(Float64Array.from({ length: n }, (_, i) => flat[i * len + j] ?? Number.NaN))
    state = valuesAt(p, -1)
    yield i1 / intervals
  }
  return { t: grid, rows, substeps, h: proc.tEnd / (intervals * substeps), n }
}

/** Keep the last finished value while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

export function PathCloudSpecimen() {
  const tk = useTokens()
  const { values: s, set } = useParams({
    which: 'double-well' as ProcessName,
    scheme: 'euler' as SdeMethod,
    n: 200,
    h: 0.02,
    showDensity: true as boolean,
  })
  const proc = PROCESSES.find((p) => p.value === s.which) ?? PROCESSES[0]
  const { scheme, n, h, showDensity } = s
  // Thousands of paths at small h take longer than a frame: a sliced job keeps the last cloud drawn while it runs.
  const stages = useMemo(
    () => [{ name: 'simulating paths', run: () => simulate(proc, scheme, h, n) }],
    [proc, scheme, h, n],
  )
  const job = useJob<Cloud>({ stages, inputs: [proc, scheme, h, n] })
  const cloud = useLastResult(job.phase === 'done' ? job.result : undefined, NO_CLOUD)
  const stale = job.phase === 'running'
  const kept = cloud.t.length

  const fp = useMemo(() => {
    if (!showDensity) return null
    if (proc.law) return null
    // Start the density as a narrow Gaussian at x₀ (the point mass smoothed over a few cells).
    const w = 0.03
    const dt = 0.005
    const ev = fokkerPlanck(
      { drift: proc.drift, sigma: proc.sigma },
      (x) => Math.exp(-((x - proc.x0) ** 2) / (2 * w * w)),
      proc.range,
      161,
      { dt, tEnd: proc.tEnd, every: Math.max(1, Math.round(proc.tEnd / dt / 300)) },
    )
    const cells = ev.x.length
    const flat = toFlat(ev.p)
    const u: number[][] = ev.t.map((_, k) => flat.slice(k * cells, (k + 1) * cells))
    const dx = (ev.x[1] ?? 0) - (ev.x[0] ?? 0)
    return { x: Array.from(ev.x), t: ev.t, u, mass: u.map((p) => p.reduce((a, v) => a + v * dx, 0)) }
  }, [proc, showDensity])
  // For each kept time of the paths, the density frame nearest in time.
  const fpAt = useMemo(() => {
    if (!fp) return null
    let j = 0
    return cloud.t.map((t) => {
      while (j + 1 < fp.t.length && Math.abs((fp.t[j + 1] ?? 0) - t) <= Math.abs((fp.t[j] ?? 0) - t)) j++
      return j
    })
  }, [fp, cloud])
  const lawX = useMemo(
    () => Array.from({ length: 161 }, (_, i) => proc.range[0] + ((proc.range[1] - proc.range[0]) * i) / 160),
    [proc],
  )

  const playback = usePlayback(kept, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [cloud, pause, seek])
  const at = Math.min(playback.frame, kept - 1)
  const tNow = cloud.t[at] ?? 0
  const shown = Math.min(cloud.n, DRAWN)
  const growing = useMemo(() => {
    const x: number[] = []
    const y: number[] = []
    for (let i = 0; i < shown; i++) {
      for (let k = 0; k <= at; k++) {
        x.push(cloud.t[k] ?? Number.NaN)
        y.push(cloud.rows[k]?.[i] ?? Number.NaN)
      }
      x.push(Number.NaN)
      y.push(Number.NaN)
    }
    const now = Array.from((cloud.rows[at] ?? new Float64Array(0)).subarray(0, shown))
    return { x, y, nowX: now.map(() => cloud.t[at] ?? 0), nowY: now }
  }, [cloud, at, shown])
  const values = useMemo(() => Array.from(cloud.rows[at] ?? []), [cloud, at])
  const finite = values.filter(Number.isFinite)
  const mean = finite.reduce((a, v) => a + v, 0) / Math.max(1, finite.length)
  const sd = Math.sqrt(finite.reduce((a, v) => a + (v - mean) ** 2, 0) / Math.max(1, finite.length))
  const density = useMemo(() => {
    if (!showDensity) return null
    if (fp && fpAt) return { x: fp.u[fpAt[at] ?? 0] ?? [], y: fp.x }
    if (proc.law && tNow > 0) return { x: proc.law(tNow)(lawX), y: lawX }
    return null
  }, [fp, fpAt, at, proc, tNow, lawX, showDensity])
  // The density axis: 1.2 × the larger peak at the final time, so the narrow start is clipped.
  const densityTop = useMemo(() => {
    const [lo, hi] = proc.range
    const last = cloud.rows[kept - 1] ?? new Float64Array(0)
    const counts = new Array<number>(BINS).fill(0)
    for (const v of last) if (v >= lo && v < hi) counts[Math.floor(((v - lo) / (hi - lo)) * BINS)] += 1
    const width = (hi - lo) / BINS
    const peaks = counts.map((c) => c / (Math.max(1, last.length) * width))
    const end = fp ? (fp.u[fp.u.length - 1] ?? []) : proc.law ? proc.law(proc.tEnd)(lawX) : []
    const peak = Math.max(...peaks, ...end)
    return 1.2 * (Number.isFinite(peak) && peak > 0 ? peak : 1)
  }, [cloud, kept, fp, proc, lawX])
  const nonFinite = values.length - finite.length

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        cloud.n === 0
          ? []
          : [
              lines([
                {
                  name: 'paths',
                  x: growing.x,
                  y: growing.y,
                  colour: tk.tab0,
                  width: 1,
                  opacity: stale ? 0.2 : 0.45,
                },
              ]),
              points([{ name: 'now', x: growing.nowX, y: growing.nowY, colour: tk.tab0, size: 3, outline: false }]),
            ],
        {
          figure: fig,
          legend: false,
          x: { label: 't', limits: [0, proc.tEnd] },
          y: { label: 'X', limits: proc.range },
        },
      ),
    [cloud, growing, proc, stale, tk],
  )
  const buildDensity = useCallback(
    (fig: Figure) => {
      const [lo, hi] = proc.range
      const finiteNow = values.filter(Number.isFinite)
      return cartesian(
        [
          ...(finiteNow.length
            ? [
                histogram(finiteNow, {
                  name: 'histogram of X(t)',
                  bins: BINS,
                  range: [lo, hi],
                  // Touching bars normalised over all the paths, so mass outside the range is missing, not spread.
                  weights: finiteNow.map(() => BINS / (values.length * (hi - lo))),
                  horizontal: true,
                  colour: tk.tab0,
                  opacity: 0.45,
                }),
              ]
            : []),
          ...(density ? [lines([{ name: 'Fokker–Planck density', x: density.x, y: density.y, colour: tk.tab1 }])] : []),
        ],
        {
          figure: fig,
          x: { label: 'density', limits: [0, densityTop] },
          y: { label: 'X', limits: proc.range },
        },
      )
    },
    [values, density, densityTop, proc, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Path clouds and their density"
      purpose="Many sample paths of an SDE drawn thin show its law spreading in time; the histogram of their values at each time matches the density from the Fokker–Planck equation."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · process" columns={1}>
            <Select label="SDE" value={s.which} options={PROCESS_OPTIONS} onChange={(which) => set({ which })} />
          </ControlPanel>
          <ControlPanel title="2 · simulation" columns={3}>
            <Choice label="scheme" value={scheme} options={SCHEMES} onChange={(v) => set({ scheme: v })} />
            <NumberField
              label="paths"
              value={n}
              onChange={(v) => set({ n: v })}
              min={10}
              max={3000}
              integer
              log
              ladder={[10, 50, 200, 1000, 3000]}
            />
            <NumberField label="step h" value={h} onChange={(v) => set({ h: v })} min={0.002} max={0.2} step={0.002} />
          </ControlPanel>
          <ControlPanel title="3 · reveal" columns={1}>
            <Toggle label="Fokker–Planck density" value={showDensity} onChange={(v) => set({ showDensity: v })} />
          </ControlPanel>
          <ControlPanel title="4 · time t" columns={1}>
            <Player controller={playback} stamp={(i) => `t = ${fmt(cloud.t[i] ?? 0)}`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        {
          label: 'steps so far',
          value: stale && cloud.n === 0 ? `simulating ${Math.round(job.progress * 100)}%` : at * cloud.substeps,
        },
        { label: 'step used', value: fmt(cloud.h) },
        { label: 'mean, sd of X(t)', value: `${fmt(mean)}, ${fmt(sd)}` },
        { label: 'non-finite paths', value: nonFinite },
        ...(fp && fpAt ? [{ label: 'density mass', value: fmt(fp.mass[fpAt[at] ?? 0] ?? Number.NaN) }] : []),
      ]}
      caption="Play to grow the paths from x₀. Left: up to 300 of the paths, each thin, drawn up to t, with their current values marked. The paths are kept about 150 times along [0, T], with the scheme's steps between (the step used is T over a whole number of steps). Right, on the same X axis: the histogram of all the paths' values at t, and the density at t: for the double well and Ornstein–Uhlenbeck from omai-engine's conservative Fokker–Planck solver (fokkerPlanck) started from a narrow bump at x₀, for geometric Brownian motion its exact log-normal law. The density axis is set by the final time, so the narrow start is clipped. In the double well the cloud splits between the two wells at ±1."
    >
      <div className="grid grid-cols-[2fr_1fr] gap-2">
        <div className="min-w-0">
          <ResponsiveChart aspect={480 / 280} build={buildPaths} />
        </div>
        <div className="min-w-0">
          <ResponsiveChart aspect={240 / 280} build={buildDensity} />
        </div>
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// Strong and weak convergence on geometric Brownian motion.

const STEPS = [0.2, 0.1, 0.05, 0.025, 0.0125]
const COUNTS = STEPS.map((h) => Math.round(1 / h))
const FINEST = Math.max(...COUNTS)
const PATHS = 3000

/** Debounce a value so a heavy study reruns once a field settles, not on every keystroke or drag. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

type Study = { value: SdeMethod; label: string; colour: string; strong: number[]; weak: number[]; order: number }

function convergence(sigma: number): Omit<Study, 'colour'>[] {
  const key = keyFromPath(0, 'conv')
  const gbm: Sde = { drift: (_t, y) => y, diffusion: (_t, y) => mul(y, sigma) }
  // X(1) = exp(1 − σ²/2 + σW(1)), W(1) the sum of the Brownian increments.
  const exact = (dw: Value) => mul(exp(mul(sum(dw, 1), sigma)), Math.exp(1 - (sigma * sigma) / 2))
  // Weak errors from the same coupled increments: the exact paths act as a control variate, so mean(X_h(1) − X(1))
  // estimates the bias E[X_h(1)] − e with far less Monte Carlo noise than comparing the mean with e.
  const increments = brownianIncrements(key, timeGrid(1, FINEST), { paths: PATHS, shape: [] })
  const target = toFlat(exact(increments))
  const start = new Array<number>(PATHS).fill(1)
  return SCHEMES.map(({ value, label }) => {
    const study = strongConvergence(key, gbm, [1], 1, exact, { method: value, steps: COUNTS, paths: PATHS })
    const weak = COUNTS.map((n) => {
      const p = sdeint(key, gbm, start, timeGrid(1, n), {
        method: value,
        increments: coarsenIncrements(increments, FINEST / n),
      })
      const approx = toFlat(valuesAt(p, -1))
      let d = 0
      for (let i = 0; i < PATHS; i++) d += (approx[i] ?? 0) - (target[i] ?? 0)
      return Math.abs(d / PATHS)
    })
    return { value, label, strong: study.errors.map((e) => e.value), weak, order: study.order }
  })
}

export function ConvergenceSpecimen() {
  const tk = useTokens()
  const { values: s, set } = useParams({ sigma: 0.8 })
  const sigma = useSettled(s.sigma)
  const stale = sigma !== s.sigma
  const results: Study[] = useMemo(() => {
    const colours = [tk.tab0, tk.tab1, tk.tab2]
    return convergence(sigma).map((r, i) => ({ ...r, colour: colours[i] ?? tk.fg }))
  }, [sigma, tk])
  const ref = (order: number, c: number) => STEPS.map((h) => c * h ** order)
  const half = ref(0.5, (results[0]?.strong[0] ?? 1) / Math.sqrt(STEPS[0]))
  const one = ref(1, (results[1]?.strong[0] ?? 1) / STEPS[0])
  const slope = (y: number[]) =>
    Math.log((y[0] ?? 1) / (y[y.length - 1] ?? 1)) / Math.log(STEPS[0] / (STEPS[STEPS.length - 1] ?? 1))
  const buildStrong = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...results.map(({ label, colour, strong }) => ({
              name: label,
              x: STEPS,
              y: strong,
              colour,
              markers: true,
              opacity: stale ? 0.4 : 1,
            })),
            { name: 'slope ½', x: STEPS, y: half, colour: tk.muted, dash: 'dashed' as const, width: 1, opacity: 0.7 },
            { name: 'slope 1', x: STEPS, y: one, colour: tk.muted, dash: 'dashed' as const, width: 1, opacity: 0.7 },
          ]),
        ],
        { figure: fig, x: { label: 'h', scale: 'log' }, y: { label: 'strong error', scale: 'log' } },
      ),
    [results, half, one, stale, tk],
  )
  const buildWeak = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            results.map(({ label, colour, weak }) => ({
              name: label,
              x: STEPS,
              y: weak,
              colour,
              markers: true,
              opacity: stale ? 0.4 : 1,
            })),
          ),
        ],
        { figure: fig, x: { label: 'h', scale: 'log' }, y: { label: 'weak error', scale: 'log' } },
      ),
    [results, stale],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Strong and weak orders of convergence"
      purpose="Euler–Maruyama's paths converge at order ½ in h but its means at order 1; Milstein's Itô correction and Platen's derivative-free scheme raise the pathwise order to 1."
      controls={
        <ControlPanel title="1 · process" columns={1}>
          <NumberField
            label="volatility σ"
            value={s.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.1}
            max={1.5}
            step={0.05}
          />
        </ControlPanel>
      }
      readouts={results.map(({ label, strong, weak, order }) => ({
        label,
        value: `strong ${fmt(order)} (ends ${fmt(slope(strong))}), weak ${fmt(slope(weak))}`,
      }))}
      caption="Geometric Brownian motion dX = X dt + σX dW on [0, 1], 3000 paths. Strong error: mean |X_h(1) − X(1)| against the exact solution driven by the same Brownian increments (omai-engine's strongConvergence; its order is the least-squares slope over all five h, beside the slope between the end points). Weak error: |mean(X_h(1) − X(1))| over coupled paths (sdeint driven by coarsened increments), which estimates the bias E[X_h(1)] − e¹ with far less Monte Carlo noise than comparing the mean with e¹."
    >
      <div className="grid gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 280} build={buildStrong} group="sde-convergence" />
        <ResponsiveChart aspect={360 / 280} build={buildWeak} group="sde-convergence" />
      </div>
    </FigureFrame>
  )
}
