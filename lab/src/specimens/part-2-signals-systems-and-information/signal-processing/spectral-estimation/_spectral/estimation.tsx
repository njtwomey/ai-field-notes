/**
 * "Spectral estimation: estimates against the true spectrum": one realisation of an AR(2) (draggable pole pair),
 * Percival and Walden's AR(4) or two sinusoids in noise, estimated by omai-engine's periodogram, Welch, Bartlett,
 * Blackman–Tukey, multitaper, AR (Burg, Yule–Walker, least squares) or MUSIC, against the exact spectrum, with the χ²
 * band of its degrees of freedom and a bias–variance sweep over replicate realisations (in a worker). The study is
 * `estimation-study.ts`.
 */
import { cartesian, band, bars, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  Choice,
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useHeldRange } from '@lab/kit/plot/data'
import {
  type ArFit,
  band as confidenceBand,
  draw,
  espritTones,
  estimate,
  type Estimator,
  type LagWindow,
  logSpectralError,
  peakDip,
  polesOf,
  type Process,
  REPLICATES,
  SEGMENT_LENGTHS,
  type SweepInput,
  type SweepResult,
  truthOf,
  type WindowName,
} from './estimation-study'

const db = (v: number) => 10 * Math.log10(Math.max(v, 1e-30))
const fmt = (v: number | undefined, d = 2) => (v === undefined || !Number.isFinite(v) ? '—' : v.toFixed(d))
const CIRCLE = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)

type ProcessKey = Process['key']
type EstimatorKey = Estimator['key']
const PROCESSES: { value: ProcessKey; label: string }[] = [
  { value: 'ar2', label: 'AR(2): one pole pair' },
  { value: 'ar4', label: 'AR(4) of Percival and Walden' },
  { value: 'tones', label: 'two sinusoids in noise' },
]
const ESTIMATORS: { value: EstimatorKey; label: string }[] = [
  { value: 'periodogram', label: 'periodogram' },
  { value: 'welch', label: 'Welch' },
  { value: 'bartlett', label: 'Bartlett' },
  { value: 'blackmanTukey', label: 'Blackman–Tukey' },
  { value: 'multitaper', label: 'multitaper' },
  { value: 'burg', label: 'AR (parametric)' },
  { value: 'music', label: 'MUSIC' },
]
const WINDOWS: { value: WindowName; label: string }[] = [
  { value: 'boxcar', label: 'rectangular' },
  { value: 'hann', label: 'Hann' },
  { value: 'hamming', label: 'Hamming' },
  { value: 'blackman', label: 'Blackman' },
  { value: 'blackmanharris', label: 'Blackman–Harris' },
]
const SHORT: Record<string, string> = {
  boxcar: 'rect.',
  hann: 'Hann',
  hamming: 'Hamm.',
  blackman: 'Black.',
  blackmanharris: 'B–H',
}
const LAG_WINDOWS: { value: LagWindow; label: string }[] = [
  { value: 'bartlett', label: 'Bartlett (triangle)' },
  { value: 'hann', label: 'Hann' },
  { value: 'boxcar', label: 'rectangular' },
]
const AR_FITS: { value: ArFit; label: string }[] = [
  { value: 'burg', label: 'Burg' },
  { value: 'yule-walker', label: 'Yule–Walker' },
  { value: 'least-squares', label: 'least squares' },
]
const SAMPLES = [128, 256, 512, 1024, 2048, 4096].map((value) => ({ value, label: String(value) }))
const SEGMENTS = SEGMENT_LENGTHS.map((value) => ({ value, label: String(value) }))
const OVERLAPS = [0, 25, 50, 75].map((value) => ({ value, label: String(value) }))
const POLE_BOX = inBox([-0.99, 0.99], [0.005, 0.99])

const DEFAULTS = {
  process: 'ar2' as ProcessKey,
  re: 0.67,
  im: 0.69,
  f1: 0.2,
  gap: 0.01,
  level: -6,
  noise: 0.3,
  n: 512,
  seed: 1,
  estimator: 'welch' as EstimatorKey,
  pWindow: 'boxcar' as WindowName,
  wNperseg: 128,
  wOverlap: 50,
  wWindow: 'hann' as WindowName,
  bNperseg: 64,
  maxLag: 32,
  lagWindow: 'bartlett' as LagWindow,
  nw: 4,
  tapers: 7,
  adaptive: true as boolean,
  order: 4,
  arFit: 'burg' as ArFit,
  sinusoids: 2,
  mOrder: 30,
  showBand: true as boolean,
  showTruth: true as boolean,
}
type Settings = typeof DEFAULTS

const PRESETS: { label: string; values: Partial<Settings> }[] = [
  {
    label: 'bias–variance: Welch segment length',
    values: {
      process: 'ar2',
      re: 0.67,
      im: 0.69,
      n: 2048,
      estimator: 'welch',
      wNperseg: 32,
      wOverlap: 50,
      wWindow: 'hann',
    },
  },
  {
    label: 'resolution against leakage: windows',
    values: {
      process: 'tones',
      f1: 0.2,
      gap: 0.012,
      level: -50,
      noise: 0.001,
      n: 512,
      estimator: 'periodogram',
      pWindow: 'boxcar',
    },
  },
  { label: 'dynamic range: AR(4)', values: { process: 'ar4', n: 1024, estimator: 'periodogram', pWindow: 'boxcar' } },
]

function processOf(s: Settings): Process {
  if (s.process === 'ar2') return { key: 'ar2', re: s.re, im: s.im }
  if (s.process === 'ar4') return { key: 'ar4' }
  return { key: 'tones', f1: s.f1, gap: s.gap, level: s.level, noise: s.noise }
}

function estimatorOf(s: Settings): Estimator {
  switch (s.estimator) {
    case 'periodogram':
      return { key: 'periodogram', window: s.pWindow }
    case 'welch':
      return { key: 'welch', nperseg: s.wNperseg, overlap: s.wOverlap, window: s.wWindow }
    case 'bartlett':
      return { key: 'bartlett', nperseg: s.bNperseg }
    case 'blackmanTukey':
      return { key: 'blackmanTukey', maxLag: s.maxLag, lagWindow: s.lagWindow }
    case 'multitaper':
      return { key: 'multitaper', nw: s.nw, tapers: s.tapers, adaptive: s.adaptive }
    case 'burg':
      return { key: 'burg', order: s.order, method: s.arFit }
    case 'music':
      return { key: 'music', sinusoids: s.sinusoids, order: s.mOrder }
  }
}

/** A value that follows another after it has stopped changing for `ms`. */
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

export function SpectralEstimationSpecimen() {
  const tk = useTokens()
  const { values: s, set } = useParams(DEFAULTS)
  // Rebuild the process and the estimator only when their own settings change (not on a reveal toggle, say).
  const processKey = JSON.stringify(processOf(s))
  const estKey = JSON.stringify(estimatorOf(s))
  const stableProcess = useMemo(() => JSON.parse(processKey) as Process, [processKey])
  const stableEst = useMemo(() => JSON.parse(estKey) as Estimator, [estKey])
  const { n, seed } = s
  const truth = useMemo(() => truthOf(stableProcess), [stableProcess])
  const x = useMemo(() => draw(stableProcess, n, String(seed)), [stableProcess, n, seed])
  const result = useMemo(() => estimate(stableEst, x), [stableEst, x])
  const view = useMemo(() => {
    const trueValues = truth.psd(result.f)
    const exclude = truth.lines.map((l) => [l.frequency - 0.005, l.frequency + 0.005] as const)
    // MUSIC's pseudospectrum has no power scale: shift it so its median sits on the true floor's median.
    const isMusic = stableEst.key === 'music'
    const median = (a: number[]) => [...a].sort((p, q) => p - q)[Math.floor(a.length / 2)] ?? 0
    const shift = isMusic ? median(trueValues.map(db)) - median(result.values.map(db)) : 0
    const ci = result.dof !== undefined && !isMusic ? confidenceBand(result.values, result.dof) : null
    return {
      f: result.f,
      est: result.values.map((u) => db(u) + shift),
      truth: trueValues.map(db),
      lower: ci ? ci.lower.map(db) : null,
      upper: ci ? ci.upper.map(db) : null,
      error: isMusic ? null : logSpectralError(result.f, result.values, trueValues, exclude),
    }
  }, [result, truth, stableEst])
  // Line powers A²/2 per tone, for the range of the PSD axis.
  const linePowers = truth.lines.map((l) => (l.amplitude * l.amplitude) / 2)
  const resolution = useMemo(() => {
    if (stableProcess.key !== 'tones') return null
    const f1 = stableProcess.f1
    const f2 = stableProcess.f1 + stableProcess.gap
    if (stableEst.key === 'music') {
      const fr = result.lineFreqs ?? []
      const ok =
        fr.length >= 2 &&
        Math.abs((fr[0] ?? 0) - f1) < stableProcess.gap / 3 &&
        Math.abs((fr[1] ?? 0) - f2) < stableProcess.gap / 3
      return { resolved: ok, text: fr.map((v) => v.toFixed(4)).join(', ') }
    }
    const d = peakDip(result.f, result.values, f1, f2)
    return { resolved: d.resolved, text: `dip ${d.dip.toFixed(1)} dB` }
  }, [stableProcess, stableEst, result])
  const esprit = useMemo(() => (stableProcess.key === 'tones' ? espritTones(x) : null), [stableProcess.key, x])
  const poles = useMemo(() => polesOf(stableProcess), [stableProcess])

  // The bias–variance sweep over the estimator's smoothing knob (twelve realisations per setting) runs in a worker
  // once the settings rest; the last finished sweep stays drawn, faded, while a new one runs.
  const sweepInput = useSettled<SweepInput>(
    useMemo(() => ({ est: stableEst, process: stableProcess, n, seed }), [stableEst, stableProcess, n, seed]),
  )
  const stages = useMemo(
    () => [
      workerStage<unknown, SweepResult | null>({
        name: 'bias–variance sweep',
        createWorker: () => new Worker(new URL('./estimation.worker.ts', import.meta.url), { type: 'module' }),
        input: (): SweepInput => sweepInput,
      }),
    ],
    [sweepInput],
  )
  const job = useJob<SweepResult | null>({ stages, inputs: [sweepInput] })
  const sweep = useLastResult<SweepResult | null>(job.phase === 'done' ? job.result : undefined, null)
  const sweepStale =
    job.phase === 'running' || (sweep !== null && JSON.stringify(sweep.input) !== JSON.stringify(sweepInput))
  const sweepIndex = sweep ? sweep.rows.findIndex((r) => String(r.v) === String(sweep.current)) : -1

  const dbRange = useHeldRange(
    (() => {
      const t = view.truth.filter(Number.isFinite)
      const top = Math.max(...t, ...linePowers.map((p) => db(p * n)))
      const bottom = Math.min(...t)
      return [Math.floor(bottom - 25), Math.ceil(top + 10)] as [number, number]
    })(),
    `${stableProcess.key}-${n}`,
  )
  const xRange = useHeldRange(padRange(extentOf(x.slice(0, 256)) ?? [-1, 1], 0.05), stableProcess.key)

  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(s.showBand && view.lower && view.upper
            ? [
                band([
                  { name: '95% band', x: view.f, lower: view.lower, upper: view.upper, colour: tk.tab0, opacity: 0.18 },
                ]),
              ]
            : []),
          ...(s.showTruth && truth.lines.length > 0
            ? [referenceLines({ x: truth.lines.map((l) => l.frequency) }, { colour: tk.muted, dash: 'dashed' })]
            : []),
          lines([
            {
              name: stableEst.key === 'music' ? 'MUSIC pseudospectrum' : 'estimate',
              x: view.f,
              y: view.est,
              colour: tk.tab0,
            },
            ...(s.showTruth ? [{ name: 'true PSD', x: view.f, y: view.truth, colour: tk.fg }] : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frequency (cycles per sample)', limits: [0, 0.5] },
          y: { label: 'PSD (dB)', limits: dbRange },
        },
      ),
    [view, truth, stableEst.key, s.showBand, s.showTruth, dbRange, tk],
  )
  const buildPoles = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'unit circle', x: CIRCLE.map(Math.cos), y: CIRCLE.map(Math.sin), colour: tk.muted, width: 1 },
          ]),
          points([{ name: 'poles', x: poles.x, y: poles.y, colour: tk.tab1, size: 8 }]),
        ],
        {
          figure: fig,
          x: { label: 'Re z', limits: [-1.15, 1.15] },
          y: { label: 'Im z', limits: [-1.15, 1.15] },
          aspect: 'equal',
          legend: false,
        },
      ),
    [poles, tk],
  )
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'x (first 256 samples)',
              x: Array.from({ length: Math.min(n, 256) }, (_, i) => i),
              y: x.slice(0, 256),
              colour: tk.tab2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sample t', limits: [0, Math.min(n, 256)] },
          y: { label: 'x_t', limits: xRange },
        },
      ),
    [x, n, xRange, tk],
  )
  const buildSweep = useCallback(
    (fig: Figure) => {
      const rows = sweep?.rows ?? []
      const cats = rows.map((r, i) => {
        const name = SHORT[String(r.v)] ?? String(r.v)
        return i === sweepIndex ? `${name} ▸` : name
      })
      return cartesian(
        rows.length > 0
          ? [
              bars(cats, [
                { name: 'bias²', values: rows.map((r) => r.bias2), colour: tk.tab3 },
                { name: 'variance', values: rows.map((r) => r.variance), colour: tk.tab4 },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: sweepStale ? 'computing…' : rows.length === 0 ? 'no smoothing knob to sweep' : undefined,
          x: { label: `${sweep?.label ?? 'knob'} (▸ current)` },
          y: { label: 'dB²' },
        },
      )
    },
    [sweep, sweepIndex, sweepStale, tk],
  )
  const dofText =
    result.dof === undefined
      ? '— (parametric)'
      : stableEst.key === 'multitaper'
        ? `${result.dof.toFixed(1)} (2k, nominal)`
        : result.dof.toFixed(1)
  const sweepRow = sweepIndex >= 0 ? sweep?.rows[sweepIndex] : undefined

  const estimatorFields = (() => {
    switch (s.estimator) {
      case 'periodogram':
        return <Select label="window" value={s.pWindow} options={WINDOWS} onChange={(v) => set({ pWindow: v })} />
      case 'welch':
        return (
          <>
            <Choice
              label="segment length L"
              value={s.wNperseg}
              options={SEGMENTS}
              onChange={(v) => set({ wNperseg: v })}
            />
            <Choice label="overlap %" value={s.wOverlap} options={OVERLAPS} onChange={(v) => set({ wOverlap: v })} />
            <Select label="window" value={s.wWindow} options={WINDOWS} onChange={(v) => set({ wWindow: v })} />
          </>
        )
      case 'bartlett':
        return (
          <Choice
            label="segment length L"
            value={s.bNperseg}
            options={SEGMENTS}
            onChange={(v) => set({ bNperseg: v })}
          />
        )
      case 'blackmanTukey':
        return (
          <>
            <NumberField
              label="max lag M"
              value={s.maxLag}
              onChange={(v) => set({ maxLag: v })}
              min={2}
              max={512}
              step={1}
              integer
            />
            <Select
              label="lag window"
              value={s.lagWindow}
              options={LAG_WINDOWS}
              onChange={(v) => set({ lagWindow: v })}
            />
          </>
        )
      case 'multitaper':
        return (
          <>
            <NumberField label="NW" value={s.nw} onChange={(v) => set({ nw: v })} min={1} max={10} step={0.5} />
            <NumberField
              label="tapers k (≤ 2NW)"
              value={s.tapers}
              onChange={(v) => set({ tapers: v })}
              min={1}
              max={19}
              step={1}
              integer
            />
            <Toggle label="adaptive weights" value={s.adaptive} onChange={(v) => set({ adaptive: v })} />
          </>
        )
      case 'burg':
        return (
          <>
            <NumberField
              label="order p"
              value={s.order}
              onChange={(v) => set({ order: v })}
              min={1}
              max={40}
              step={1}
              integer
            />
            <Select label="fit" value={s.arFit} options={AR_FITS} onChange={(v) => set({ arFit: v })} />
          </>
        )
      case 'music':
        return (
          <>
            <NumberField
              label="sinusoids K"
              value={s.sinusoids}
              onChange={(v) => set({ sinusoids: v })}
              min={1}
              max={4}
              step={1}
              integer
            />
            <NumberField
              label="matrix size m"
              value={s.mOrder}
              onChange={(v) => set({ mOrder: v })}
              min={6}
              max={80}
              step={1}
              integer
            />
          </>
        )
    }
  })()

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Spectral estimation: estimates against the true spectrum"
      purpose="Every nonparametric estimate trades variance for bias: averaging or smoothing narrows the confidence band but blurs peaks; windows trade resolution for leakage; parametric estimates are smooth but only as good as their model."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="text-muted-foreground">presets</span>
            {PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                className="rounded-md border border-border px-2 py-1 hover:bg-muted"
                aria-label={`preset: ${p.label}`}
                onClick={() => set(p.values)}
              >
                {p.label}
              </button>
            ))}
          </div>
          <ControlPanel title="1 · process" columns={4}>
            <Select label="process" value={s.process} options={PROCESSES} onChange={(v) => set({ process: v })} />
            {s.process === 'ar2' && (
              <>
                <NumberField
                  label="pole Re z"
                  value={s.re}
                  onChange={(v) => set({ re: v })}
                  min={-0.99}
                  max={0.99}
                  step={0.005}
                />
                <NumberField
                  label="pole Im z"
                  value={s.im}
                  onChange={(v) => set({ im: v })}
                  min={0.005}
                  max={0.99}
                  step={0.005}
                />
              </>
            )}
            {s.process === 'tones' && (
              <>
                <NumberField
                  label="f₁ (cycles/sample)"
                  value={s.f1}
                  onChange={(v) => set({ f1: v })}
                  min={0.02}
                  max={0.4}
                  step={0.001}
                />
                <NumberField
                  label="separation f₂ − f₁"
                  value={s.gap}
                  onChange={(v) => set({ gap: v })}
                  min={0.001}
                  max={0.08}
                  step={0.001}
                />
                <NumberField
                  label="second tone (dB)"
                  value={s.level}
                  onChange={(v) => set({ level: v })}
                  min={-80}
                  max={0}
                  step={1}
                />
                <NumberField
                  label="noise sd"
                  value={s.noise}
                  onChange={(v) => set({ noise: v })}
                  min={0.001}
                  max={2}
                  step={0.001}
                />
              </>
            )}
          </ControlPanel>
          <ControlPanel title="2 · data" columns={2}>
            <Choice label="samples n" value={n} options={SAMPLES} onChange={(v) => set({ n: v })} />
            <NumberField
              label="realisation"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={50}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="3 · estimator" columns={4}>
            <Select
              label="estimator"
              value={s.estimator}
              options={ESTIMATORS}
              onChange={(v) => set({ estimator: v })}
            />
            {estimatorFields}
          </ControlPanel>
          <ControlPanel title="4 · reveal" columns={2}>
            <Toggle label="95% confidence band" value={s.showBand} onChange={(v) => set({ showBand: v })} />
            <Toggle label="true spectrum" value={s.showTruth} onChange={(v) => set({ showTruth: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'estimator', value: result.note },
        { label: 'degrees of freedom ν', value: dofText },
        { label: 'bias (mean dB error, this realisation)', value: view.error ? `${fmt(view.error.bias)} dB` : '—' },
        { label: 'spread (sd of dB error)', value: view.error ? `${fmt(view.error.sd)} dB` : '—' },
        { label: 'log-spectral distance', value: view.error ? `${fmt(view.error.distance)} dB` : '—' },
        { label: `bias² over ${REPLICATES} realisations`, value: sweepRow ? `${fmt(sweepRow.bias2)} dB²` : '—' },
        { label: `variance over ${REPLICATES} realisations`, value: sweepRow ? `${fmt(sweepRow.variance)} dB²` : '—' },
        ...(resolution
          ? [
              { label: 'two tones separate', value: `${resolution.resolved ? 'yes' : 'no'} (${resolution.text})` },
              { label: 'ESPRIT frequencies', value: esprit ? esprit.map((v) => v.toFixed(4)).join(', ') : '—' },
            ]
          : []),
      ]}
      caption="omai-engine's periodogram, welch, bartlettSpectrum, blackmanTukey, multitaper, burg, yuleWalker, arx (least squares), arSpectrum, music, esprit and spectralConfidenceInterval on series whose exact PSD is known (ink). Drag the pole in the z-plane (AR(2)) or the tone f₁ on the spectrum. The band is the χ² 95% interval from the estimator's equivalent degrees of freedom (it holds away from spectral lines; for multitaper the nominal 2k). The lower-right panel repeats the estimate on 12 fresh realisations at each setting of the smoothing knob (in a worker, once the settings rest): bias² rises and variance falls as the estimate smooths more. Vertical dashed lines mark the true sinusoids; MUSIC's pseudospectrum is shifted to the floor's level, since its height carries no power."
    >
      <div className="grid gap-2 md:grid-cols-3">
        <ResponsiveChart
          className="min-w-0 md:col-span-2"
          aspect={720 / 340}
          narrowAspect={1.3}
          build={buildSpectrum}
          overlay={
            s.process === 'tones' ? (
              <DraggableLine
                axis="x"
                value={s.f1}
                onChange={(v) => set({ f1: Math.round(Math.min(0.4, Math.max(0.02, v)) * 1000) / 1000 })}
                min={0.02}
                max={0.4}
                step={0.001}
                label="f₁"
                colour={tk.tab0}
              />
            ) : undefined
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          narrowAspect={1}
          build={buildPoles}
          overlay={
            s.process === 'ar2' ? (
              <DraggablePoints
                points={[[s.re, s.im]]}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ re: Math.round(p[0] * 1000) / 1000, im: Math.round(p[1] * 1000) / 1000 })
                }}
                constrain={POLE_BOX}
                colour={tk.tab1}
                labels={['pole']}
              />
            ) : undefined
          }
        />
        <ResponsiveChart className="min-w-0 md:col-span-2" aspect={720 / 200} narrowAspect={1.8} build={buildSeries} />
        <ResponsiveChart
          className="min-w-0"
          aspect={1.2}
          narrowAspect={1.4}
          build={buildSweep}
          style={{ opacity: sweepStale ? 0.5 : 1 }}
        />
      </div>
    </FigureFrame>
  )
}
