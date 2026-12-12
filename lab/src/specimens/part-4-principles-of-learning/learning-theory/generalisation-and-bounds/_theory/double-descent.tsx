/**
 * Double descent with random features, on omai-engine (the study, composed from matmul, relu, cos and lstsq, is in
 * double-descent-study.ts and runs in a worker): test error, training error and weight norm against the number of
 * features p, with the fit along a slice through input space at a chosen p.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, type Range } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'
import type { DoubleDescentInput, DoubleDescentResult, FeatureKind } from './double-descent-study'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')
const KINDS: { value: FeatureKind; label: string }[] = [
  { value: 'relu', label: 'random ReLU features' },
  { value: 'fourier', label: 'random Fourier features' },
]
const EMPTY: DoubleDescentResult = {
  features: [1],
  n: 1,
  testError: [Number.NaN],
  testErrorMedian: [Number.NaN],
  trainError: [Number.NaN],
  weightNorm: [Number.NaN],
  nullError: 1,
  slice: { t: [], truth: [], fits: [[]] },
}
const LOW = 1e-3
const HIGH = 100
const clip = (a: readonly number[]) => a.map((v) => Math.min(HIGH, Math.max(LOW, v)))

/** Whole decades about the positive values, for a log axis. */
const decades = (values: readonly number[]): Range => {
  const [lo, hi] = extentOf(values.filter((v) => v > 0 && Number.isFinite(v))) ?? [0.1, 10]
  return [10 ** Math.floor(Math.log10(Math.max(LOW, lo))), 10 ** Math.ceil(Math.log10(hi))]
}

/** The value, once it has stopped changing for `ms`: the study runs when a control settles. */
function useSettled<T>(value: T, ms = 300): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** Keep the last finished value while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

export function DoubleDescentSpecimen() {
  const tk = useTokens()
  const { values: v, set } = useParams({
    n: 40,
    dimension: 8,
    noise: 0.3,
    seed: 6,
    kind: 'relu' as FeatureKind,
    ridge: 0,
    repeats: 10,
  })
  const { n, dimension, noise, seed, kind, ridge, repeats } = v
  const inputs = useMemo<DoubleDescentInput>(
    () => ({ n, dimension, noise, kind, ridge, repeats, seed }),
    [n, dimension, noise, kind, ridge, repeats, seed],
  )
  const at0 = useSettled(inputs)
  const stages = useMemo(
    () => [
      workerStage<unknown, DoubleDescentResult>({
        name: 'fitting random features',
        createWorker: () => new Worker(new URL('./double-descent.worker.ts', import.meta.url), { type: 'module' }),
        input: (): DoubleDescentInput => at0,
      }),
    ],
    [at0],
  )
  const job = useJob<DoubleDescentResult>({ stages, inputs: [at0] })
  const r = useLastResult(job.phase === 'done' ? job.result : undefined, EMPTY)
  const stale = job.phase === 'running' || at0 !== inputs
  const ps = r.features
  const playback = usePlayback(ps.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [ps.length, pause, seek])
  const at = Math.min(playback.frame, ps.length - 1)
  const p = ps[at]
  const nearest = (value: number) => {
    let best = 0
    ps.forEach((q, i) => {
      if (Math.abs(Math.log(q) - Math.log(value)) < Math.abs(Math.log(ps[best]) - Math.log(value))) best = i
    })
    pause()
    seek(best)
  }
  const pMax = Math.max(2, ps[ps.length - 1])
  const normRange = useHeldRange(decades(r.weightNorm), `${n}/${dimension}/${noise}/${kind}/${ridge}`)
  const fit = useMemo(() => (r.slice.fits[at] ?? []).map((y) => Math.max(-3, Math.min(3, y))), [r, at])
  const opacity = stale ? 0.5 : 1

  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'p = n', x: [r.n, r.n], y: [LOW, HIGH], colour: tk.fg, dash: 'dashed', width: 1 },
            { name: 'test (median)', x: ps, y: clip(r.testErrorMedian), colour: tk.tab0, markers: true, opacity },
            {
              name: 'test (mean, dashed)',
              x: ps,
              y: clip(r.testError),
              colour: tk.tab0,
              dash: 'dashed',
              width: 1,
              opacity,
            },
            { name: 'train', x: ps, y: clip(r.trainError), colour: tk.tab1, opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'error against features',
          x: { label: 'features p', scale: 'log', limits: [1, pMax] },
          y: { label: 'mean squared error', scale: 'log', limits: [LOW, HIGH] },
        },
      ),
    [r, ps, pMax, opacity, tk],
  )
  const buildNorm = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'p = n', x: [r.n, r.n], y: normRange, colour: tk.fg, dash: 'dashed', width: 1 },
            { name: '‖w‖₂', x: ps, y: r.weightNorm.map((w) => Math.max(LOW, w)), colour: tk.tab2, opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'weight norm',
          x: { label: 'features p', scale: 'log', limits: [1, pMax] },
          y: { label: '‖w‖₂', scale: 'log', limits: normRange },
        },
      ),
    [r, ps, pMax, normRange, opacity, tk],
  )
  const buildSlice = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'f', x: r.slice.t, y: r.slice.truth, colour: tk.fg, dash: 'dashed' },
            { name: 'fit', x: r.slice.t, y: fit, colour: tk.tab0, opacity },
          ]),
        ],
        {
          figure: fig,
          title: `fit along a slice, p = ${p}`,
          x: { label: 'position t along a direction in input space', limits: [-3, 3] },
          y: { label: 'f(x), fit', limits: [-3, 3] },
        },
      ),
    [r, fit, p, opacity, tk],
  )
  const marker = <DraggableLine axis="x" value={p} onChange={nearest} min={1} max={pMax} label={`p = ${p}`} />
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Double descent"
      purpose="With p random features fitted by least squares to n noisy points, the test error falls, rises to a peak at the interpolation threshold p = n, where the single interpolating solution has a huge norm, and falls again as the minimum-norm interpolant gets smoother; a ridge penalty removes the peak."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · problem" columns={4}>
            <NumberField
              label="training points n"
              value={n}
              onChange={(c) => set({ n: c })}
              min={5}
              max={200}
              integer
              ladder={[20, 40, 80]}
            />
            <NumberField
              label="input dimension d"
              value={dimension}
              onChange={(c) => set({ dimension: c })}
              min={2}
              max={50}
              integer
              ladder={[5, 8, 20]}
            />
            <NumberField
              label="noise σ"
              value={noise}
              onChange={(c) => set({ noise: c })}
              min={0}
              max={1}
              step={0.05}
            />
            <NumberField label="seed" value={seed} onChange={(c) => set({ seed: c })} min={0} max={9999} integer />
          </ControlPanel>
          <ControlPanel title="2 · model" columns={3}>
            <Select label="features" value={kind} options={KINDS} onChange={(c) => set({ kind: c })} />
            <NumberField
              label="ridge λ"
              value={ridge}
              onChange={(c) => set({ ridge: c })}
              min={0}
              ladder={[0, 1e-4, 1e-3, 1e-2, 1e-1]}
            />
            <NumberField
              label="repeats per p"
              value={repeats}
              onChange={(c) => set({ repeats: c })}
              min={1}
              max={100}
              integer
              ladder={[5, 10, 30]}
            />
          </ControlPanel>
          <Player controller={playback} stamp={(i) => `p = ${ps[i] ?? 1}`} />
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'p', value: p },
        { label: 'p / n', value: fmt(p / r.n, 2) },
        { label: 'test MSE (median)', value: fmt(r.testErrorMedian[at]) },
        { label: 'train MSE', value: fmt(r.trainError[at]) },
        { label: '‖w‖₂', value: fmt(r.weightNorm[at]) },
        { label: 'predict 0', value: fmt(r.nullError) },
      ]}
      caption="The study (double-descent-study.ts, on omai-engine): x ~ N(0, I_d), y = (β·x + sin 2γ·x)/√2 + σε; features max(0, a·x/√d) or cos(a·x/√d + b) with random a, b; output weights by lstsq (minimum norm once p ≥ n) or ridge. Left: median and mean test error over the repeats, and the training error, which reaches 0 at p = n (dashed ink line). Middle: the mean weight norm. Right: the first repeat's fit along a line through input space at the chosen p, against f. Play p, or drag the p marker on the left or middle chart; errors are clipped to [10⁻³, 100]."
    >
      {/* Marks the figure busy while the worker computes, so screenshots wait for the answer. */}
      <span aria-busy={stale} className="hidden" />
      <div className="grid gap-2 md:grid-cols-3">
        <div className="min-w-0">
          <ResponsiveChart aspect={1.05} narrowAspect={1.4} build={buildError} overlay={marker} />
        </div>
        <div className="min-w-0">
          <ResponsiveChart aspect={1.05} narrowAspect={1.4} build={buildNorm} overlay={marker} />
        </div>
        <div className="min-w-0">
          <ResponsiveChart aspect={1.05} narrowAspect={1.4} build={buildSlice} />
        </div>
      </div>
    </FigureFrame>
  )
}
