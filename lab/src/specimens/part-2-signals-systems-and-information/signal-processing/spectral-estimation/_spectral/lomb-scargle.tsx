/**
 * "Lomb–Scargle: spectra from uneven sampling": a sinusoid observed at uneven times (random, with gaps, or nightly with
 * seasons; `spectral-data.ts`), its Lomb–Scargle periodogram (omai-engine's `lombScargle` in its classic, floating-mean
 * and weighted forms, with Baluev's `falseAlarmLevel` and `falseAlarmProbability`), the spectral window of the
 * sampling, and the periodogram of the data put on a regular grid.
 */
import { falseAlarmLevel, falseAlarmProbability, lombScargle, periodogram } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { useCallback, useDeferredValue, useMemo } from 'react'
import { useHeldRange } from '@lab/kit/plot/data'
import { gridSamples, lombScargleGrid, spectralWindow, type UnevenSampling, unevenSinusoid } from './spectral-data'

const TAU = 2 * Math.PI
const SAMPLING: { value: UnevenSampling; label: string }[] = [
  { value: 'random', label: 'random times' },
  { value: 'gaps', label: 'random, with gaps' },
  { value: 'seasonal', label: 'nightly and seasonal (astronomy)' },
]
type Method = 'classic' | 'floating-mean' | 'generalised'
const METHODS: { value: Method; label: string }[] = [
  { value: 'classic', label: 'classic' },
  { value: 'floating-mean', label: 'floating mean' },
  { value: 'generalised', label: 'generalised (weighted)' },
]
type Grid = 'linear' | 'zero-fill'
const GRIDS: { value: Grid; label: string }[] = [
  { value: 'linear', label: 'linearly interpolated' },
  { value: 'zero-fill', label: 'zero-filled' },
]
const FMAX = 2.5
const FREQ_AXIS = { label: 'frequency (cycles per day)', limits: [0, FMAX] as [number, number] }

interface Spectra {
  readonly f: number[]
  readonly power: number[]
  readonly window: number[]
  readonly level: number
  readonly peak: number
  readonly fap: number
  readonly pf: number[]
  readonly pg: number[]
  readonly gridBest: number
}

function spectraOf(
  t: readonly number[],
  y: readonly number[],
  dy: readonly number[],
  method: Method,
  grid: Grid,
): Spectra {
  const f = lombScargleGrid(t, 4, FMAX)
  const omega = f.map((v) => TAU * v)
  // Classic: no offset term, on the data less its mean; generalised: weights 1/dy² with a floating mean.
  const mean = y.reduce((a, b) => a + b, 0) / Math.max(y.length, 1)
  const power = toFlat(
    method === 'classic'
      ? lombScargle(
          t,
          y.map((v) => v - mean),
          omega,
          { normalize: 'normalize', floatingMean: false },
        )
      : lombScargle(t, y, omega, {
          normalize: 'normalize',
          floatingMean: true,
          ...(method === 'generalised' ? { weights: dy.map((v) => 1 / (v * v)) } : {}),
        }),
  )
  const best = power.indexOf(Math.max(...power))
  const fapOptions = { t, fmax: FMAX, method: 'baluev' as const }
  // A regular grid fine enough for every frequency shown: spacing 1/(2 FMAX).
  const regular = gridSamples(t, y, 1 / (2 * FMAX), grid)
  const pg = periodogram(regular, { fs: 2 * FMAX, detrend: 'constant' })
  const pv = toFlat(pg.values)
  const pf = toFlat(pg.frequencies)
  const pmax = Math.max(...pv.slice(1))
  return {
    f,
    power,
    window: spectralWindow(t, f),
    level: method === 'classic' ? Number.NaN : (falseAlarmLevel([0.01], fapOptions)[0] ?? Number.NaN),
    peak: f[best] ?? Number.NaN,
    fap: method === 'classic' ? Number.NaN : (falseAlarmProbability([power[best] ?? 0], fapOptions)[0] ?? Number.NaN),
    pf,
    pg: pv.map((v) => v / pmax),
    gridBest: pf[pv.indexOf(pmax)] ?? Number.NaN,
  }
}

export function LombScargleSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({
    sampling: 'random' as UnevenSampling,
    n: 120,
    gapFraction: 0.3,
    noise: 0.7,
    f0: 0.9,
    method: 'floating-mean' as Method,
    grid: 'linear' as Grid,
    heteroscedastic: false as boolean,
    fap: true as boolean,
    aliases: true as boolean,
  })
  const { sampling, n, gapFraction, noise, f0, method, grid, heteroscedastic } = values
  // Seasonal sampling needs years to show its yearly alias.
  const span = sampling === 'seasonal' ? 730 : 100
  const data = useMemo(
    () => unevenSinusoid('lomb-scargle', { n, span, sampling, gapFraction, frequency: f0, noise, heteroscedastic }),
    [n, span, sampling, gapFraction, f0, noise, heteroscedastic],
  )
  // The spectra take up to a few hundred milliseconds on seasonal sampling: they follow a deferred copy of the data, so
  // dragging f₀ stays smooth and the curves catch up (faded while they lag).
  const shown = useDeferredValue(data)
  const deferredMethod = useDeferredValue(method)
  const deferredGrid = useDeferredValue(grid)
  const s = useMemo(
    () => spectraOf(shown.t, shown.y, shown.dy, deferredMethod, deferredGrid),
    [shown, deferredMethod, deferredGrid],
  )
  const stale = shown !== data || deferredMethod !== method || deferredGrid !== grid
  const opacity = stale ? 0.5 : 1
  const { t, y } = data
  const T = Math.max(...t) - Math.min(...t)
  const isTrue = (f: number) => Math.abs(f - f0) < 1 / T
  const aliases = sampling === 'seasonal' ? [f0 - 1, f0 + 1, 1 - f0].filter((v) => v > 0 && v < FMAX) : ([] as number[])
  const curve = useMemo(() => {
    const lo = Math.min(...data.t)
    const span = Math.max(...data.t) - lo
    const ts = Array.from({ length: 1200 }, (_, i) => lo + (i * span) / 1199)
    return { t: ts, y: ts.map(data.clean) }
  }, [data])
  const timeRange = useHeldRange(extentOf(t) ?? [0, span], String(span))
  const yRange = useHeldRange(padRange(extentOf(y) ?? [-2, 2], 0.05), 'y')

  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'true signal', x: curve.t, y: curve.y, colour: tk.fg, width: 1 }]),
          points([{ name: 'samples', x: t, y, colour: tk.tab0, size: 4 }]),
        ],
        { figure: fig, x: { label: 'time (days)', limits: timeRange }, y: { label: 'y', limits: yRange } },
      ),
    [curve, t, y, timeRange, yRange, tk],
  )
  const buildWindow = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'spectral window', x: s.f, y: s.window, colour: tk.tab2, opacity }])], {
        figure: fig,
        x: FREQ_AXIS,
        y: { label: 'spectral window', limits: [0, 1.05] },
      }),
    [s, opacity, tk],
  )
  const buildLs = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(values.fap && Number.isFinite(s.level)
            ? [referenceLines({ y: [{ value: s.level, label: 'FAP 1%' }] }, { colour: tk.muted, dash: 'dashed' })]
            : []),
          ...(values.aliases && aliases.length > 0
            ? [
                referenceLines(
                  { x: aliases.map((a, i) => (i === 0 ? { value: a, label: 'aliases' } : { value: a })) },
                  { colour: tk.muted, dash: 'dashed' },
                ),
              ]
            : []),
          lines([{ name: `Lomb–Scargle (${method})`, x: s.f, y: s.power, colour: tk.tab0, opacity }]),
        ],
        { figure: fig, x: FREQ_AXIS, y: { label: 'Lomb–Scargle power', limits: [0, 1] } },
      ),
    [s, opacity, method, values.fap, values.aliases, aliases, tk],
  )
  const buildPeriodogram = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [{ value: f0, label: 'f₀' }] }, { colour: tk.muted, dash: 'dashed' }),
          lines([{ name: `periodogram (${grid})`, x: s.pf, y: s.pg, colour: tk.tab1, opacity }]),
        ],
        { figure: fig, x: FREQ_AXIS, y: { label: 'periodogram / peak', limits: [0, 1.05] } },
      ),
    [s, opacity, f0, grid, tk],
  )
  const fapText = Number.isFinite(s.fap)
    ? s.fap < 1e-4
      ? s.fap.toExponential(1)
      : s.fap.toFixed(4)
    : '— (needs a floating mean)'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Lomb–Scargle: spectra from uneven sampling"
      purpose="Fitting a sinusoid at each frequency needs no regular grid, so the Lomb–Scargle periodogram finds the tone where an interpolated periodogram smears it; the sampling pattern still creates aliases, read off the spectral window."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · sampling" columns={4}>
            <Select label="pattern" value={sampling} options={SAMPLING} onChange={(v) => set({ sampling: v })} />
            <NumberField
              label="samples n"
              value={n}
              onChange={(v) => set({ n: v })}
              min={20}
              max={400}
              step={5}
              integer
            />
            <NumberField
              label="gap fraction (clouded nights)"
              value={gapFraction}
              onChange={(v) => set({ gapFraction: v })}
              min={0}
              max={0.8}
              step={0.05}
            />
            <NumberField
              label="noise sd"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0.05}
              max={3}
              step={0.05}
            />
          </ControlPanel>
          <ControlPanel title="2 · signal" columns={1}>
            <NumberField
              label="true frequency f₀ (cycles per day)"
              value={f0}
              onChange={(v) => set({ f0: v })}
              min={0.02}
              max={2.4}
              step={0.001}
            />
          </ControlPanel>
          <ControlPanel title="3 · estimates" columns={3}>
            <Select label="Lomb–Scargle" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
            <Select
              label="regular-grid periodogram of"
              value={grid}
              options={GRIDS}
              onChange={(v) => set({ grid: v })}
            />
            <Toggle label="unequal error bars" value={heteroscedastic} onChange={(v) => set({ heteroscedastic: v })} />
          </ControlPanel>
          <ControlPanel title="4 · reveal" columns={2}>
            <Toggle label="1% false-alarm level" value={values.fap} onChange={(v) => set({ fap: v })} />
            <Toggle label="alias positions" value={values.aliases} onChange={(v) => set({ aliases: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        {
          label: 'Lomb–Scargle highest peak',
          value: `${s.peak.toFixed(4)} (${isTrue(s.peak) ? 'true' : 'alias or noise'})`,
        },
        { label: 'false-alarm probability', value: fapText },
        {
          label: 'regular grid highest peak',
          value: `${s.gridBest.toFixed(4)} (${isTrue(s.gridBest) ? 'true' : 'wrong'})`,
        },
        { label: 'samples', value: t.length },
        { label: 'span T', value: `${T.toFixed(0)} days` },
        { label: 'mean rate', value: `${(t.length / T).toFixed(2)} per day` },
        { label: 'peak width ≈ 1/T', value: (1 / T).toFixed(4) },
      ]}
      caption="omai-engine's lombScargle (with Baluev's falseAlarmLevel and falseAlarmProbability) and periodogram, on a sinusoid at uneven times; the spectral window and the regular grid are composed in the page's helpers. Drag f₀ on the Lomb–Scargle panel. Random sampling has no hard Nyquist limit: Lomb–Scargle finds f₀ well above the mean rate's half, while linear interpolation acts as a low-pass and the zero-filled grid inherits the sampling's sidelobes. Switch to nightly and seasonal sampling: the spectral window peaks at 1 cycle per day, so f₀ reappears at |1 − f₀| and 1 + f₀ (dashed), sometimes higher than the true peak."
    >
      <div className="grid gap-2 md:grid-cols-5">
        <ResponsiveChart className="min-w-0 md:col-span-3" aspect={720 / 260} narrowAspect={1.5} build={buildTime} />
        <ResponsiveChart className="min-w-0 md:col-span-2" aspect={480 / 260} narrowAspect={1.5} build={buildWindow} />
        <ResponsiveChart
          className="min-w-0 md:col-span-3"
          aspect={720 / 320}
          narrowAspect={1.3}
          build={buildLs}
          overlay={
            <DraggableLine
              axis="x"
              value={f0}
              onChange={(v) => set({ f0: Math.round(Math.min(2.4, Math.max(0.02, v)) * 1000) / 1000 })}
              min={0.02}
              max={2.4}
              step={0.001}
              label="f₀"
              colour={tk.tab0}
            />
          }
        />
        <ResponsiveChart
          className="min-w-0 md:col-span-2"
          aspect={480 / 320}
          narrowAspect={1.3}
          build={buildPeriodogram}
        />
      </div>
    </FigureFrame>
  )
}
