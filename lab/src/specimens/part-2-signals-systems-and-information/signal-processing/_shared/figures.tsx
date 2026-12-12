/**
 * Specimens shared by the signal-processing pages: the spectrogram of a chirp beside its Welch PSD, low-pass filters
 * with causal and zero-phase filtering, a Morlet scalogram and the sifting of one intrinsic mode function. Maths is
 * omai-engine's (`spectrogram`, `welch`, `magnitudeDb`, `butter`, `cheby1`, `cheby2`, `firwin`, `sosfilt`,
 * `sosfiltfilt`, `cwt`, `emdAlgorithm`), composed in `./compute` where a figure needs more.
 */
import {
  butter,
  cheby1,
  cheby2,
  cwt,
  filtfilt,
  firwin,
  frequencyResponse,
  lfilter,
  magnitudeDb,
  sosfilt,
  sosfiltfilt,
  spectrogram,
  welch,
  type WindowSpec,
} from 'omai-engine/signal'
import { absComplex, toFlat, type Value } from 'omai-engine/tensor'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { useCallback, useMemo } from 'react'
import { useHeldRange } from '@lab/kit/plot/data'
import { noise } from '../_transforms/common'
import { linearChirp, siftTrace } from './compute'

/** The rows of a `[rows, cols]` value. */
const rowsOf = (v: Value) => {
  const [r = 0, c = 0] = v.shape
  const flat = toFlat(v)
  return Array.from({ length: r }, (_, i) => flat.slice(i * c, (i + 1) * c))
}

const times = (n: number, fs: number) => Array.from({ length: n }, (_, i) => i / fs)

// ---------------------------------------------------------------------------------------------------------------------
// 1. Spectrogram of a chirp.

const FS = 1000
const N = 4000

type SpecWindow = 'hann' | 'boxcar' | 'blackman'

export function ChirpSpectrogramSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ f1: 400, nperseg: 128, win: 'hann' as SpecWindow, sweep: false as boolean })
  const { f1, nperseg, win } = values
  const x = useMemo(() => {
    const c = linearChirp(times(N, FS), 10, N / FS, f1)
    const w = noise('chirp-noise', N, 0.3)
    return c.map((v, i) => v + (w[i] ?? 0))
  }, [f1])
  const view = useMemo(() => {
    const window: WindowSpec = win
    const sg = spectrogram(x, { fs: FS, nperseg, noverlap: Math.floor((nperseg * 3) / 4), window })
    // Display only: clip 60 dB below the peak so the noise floor does not take the colour scale.
    return {
      t: toFlat(sg.times),
      f: toFlat(sg.frequencies),
      z: rowsOf(magnitudeDb(sg.values, { power: true, topDb: 60 })),
    }
  }, [x, nperseg, win])
  const psd = useMemo(() => {
    const w = welch(x, { fs: FS, nperseg: 256 })
    return { f: toFlat(w.frequencies), db: toFlat(magnitudeDb(w.values, { power: true })) }
  }, [x])
  const df = FS / nperseg
  const dt = nperseg / 4 / FS
  const powerRange = useHeldRange(padRange(extentOf(psd.db) ?? [-60, 0], 0.05))
  const buildSpectrogram = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(view.z, { x: view.t, y: view.f, smooth: 'cells', ramp: 'blues', label: 'power (dB)' }),
          ...(values.sweep
            ? [lines([{ name: 'true sweep', x: [0, N / FS], y: [10, f1], colour: t.fg, dash: 'dashed' as const }])]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'time (s)', limits: [0, N / FS] },
          y: { label: 'frequency (Hz)', limits: [0, FS / 2] },
        },
      ),
    [view, values.sweep, f1, t],
  )
  const buildPsd = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'Welch PSD', x: psd.db, y: psd.f, colour: t.tab0 }])], {
        figure: fig,
        x: { label: 'PSD (dB/Hz)', limits: powerRange },
        y: { label: 'frequency (Hz)', limits: [0, FS / 2] },
      }),
    [psd, powerRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Spectrogram of a linear chirp"
      purpose="A short-time spectrum trades time resolution for frequency resolution: long segments give narrow frequency bins but smear the sweep in time; the Welch average (right) loses the time axis altogether."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · signal">
            <NumberField
              label="end frequency f₁ (Hz)"
              value={f1}
              onChange={(v) => set({ f1: v })}
              min={50}
              max={490}
              step={10}
            />
          </ControlPanel>
          <ControlPanel title="2 · analysis" columns={2}>
            <Select
              label="segment length"
              value={nperseg}
              options={[32, 64, 128, 256, 512]}
              onChange={(v) => set({ nperseg: v })}
            />
            <Select
              label="window"
              value={win}
              options={['hann', 'boxcar', 'blackman'] as const}
              onChange={(v) => set({ win: v })}
            />
          </ControlPanel>
          <ControlPanel title="3 · reveal">
            <Toggle label="true sweep f(t)" value={values.sweep} onChange={(v) => set({ sweep: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'frequency bin', value: `${df.toFixed(2)} Hz` },
        { label: 'hop', value: `${(dt * 1000).toFixed(0)} ms` },
        { label: 'segments', value: String(view.t.length) },
      ]}
      caption="A linear chirp (10 Hz → f₁ over 4 s at 1 kHz) plus white noise of sd 0.3; omai-engine spectrogram with 75% overlap, in dB, clipped 60 dB below the peak for display. Try segment length 32 against 512: the sweep blurs along frequency or along time. The Welch PSD (omai-engine welch, right) shares the frequency axis."
    >
      <div className="grid gap-2 lg:grid-cols-[2.2fr_1fr]">
        <ResponsiveChart className="min-w-0" aspect={500 / 300} narrowAspect={1.3} build={buildSpectrogram} />
        <ResponsiveChart className="min-w-0" aspect={230 / 300} narrowAspect={1.3} build={buildPsd} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Filter design and filtering.

type FilterFamily = 'butter' | 'cheby1' | 'cheby2' | 'fir'
const FAMILIES: { value: FilterFamily; label: string }[] = [
  { value: 'butter', label: 'Butterworth' },
  { value: 'cheby1', label: 'Chebyshev I (1 dB ripple)' },
  { value: 'cheby2', label: 'Chebyshev II (40 dB stop)' },
  { value: 'fir', label: 'FIR, Hamming window' },
]

const FILTER_FS = 500

export function FilterSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ family: 'butter' as FilterFamily, order: 4, cutoff: 40, zero: true as boolean })
  const { family, order, cutoff } = values
  const fs = FILTER_FS
  // FIR taps, or an IIR design as sections (to run and to plot) and as polynomials (to count the coefficients).
  const design = useMemo(() => {
    if (family === 'fir') return { kind: 'fir' as const, b: toFlat(firwin(8 * order + 1, cutoff, { fs })) }
    const make = <O extends 'ba' | 'sos'>(output: O) =>
      family === 'butter'
        ? butter(order, cutoff, { fs, output })
        : family === 'cheby1'
          ? cheby1(order, 1, cutoff, { fs, output })
          : cheby2(order, 40, cutoff, { fs, output })
    const ba = make('ba')
    return { kind: 'iir' as const, sos: make('sos'), counts: [ba.num.shape[0] ?? 0, ba.den.shape[0] ?? 0] }
  }, [family, order, cutoff, fs])
  const response = useMemo(() => {
    // A response is an amplitude, so its level is 20 log₁₀ |H|.
    const r = frequencyResponse(design.kind === 'fir' ? { b: design.b } : design.sos, 512, { fs })
    return { f: toFlat(r.w), db: toFlat(magnitudeDb(r.h)).map((v) => Math.max(v, -100)) }
  }, [design, fs])
  const signal = useMemo(() => {
    const tt = times(500, fs)
    const clean = tt.map((s) => Math.sin(2 * Math.PI * 5 * s))
    const w = noise('filter-noise', 500, 0.2)
    const x = tt.map((s, i) => (clean[i] ?? 0) + 0.5 * Math.sin(2 * Math.PI * 80 * s) + (w[i] ?? 0))
    return { t: tt, clean, x }
  }, [fs])
  const out = useMemo(
    () =>
      design.kind === 'fir'
        ? { causal: toFlat(lfilter(design.b, [1], signal.x)), zero: toFlat(filtfilt(design.b, [1], signal.x)) }
        : { causal: toFlat(sosfilt(design.sos, signal.x)), zero: toFlat(sosfiltfilt(design.sos, signal.x)) },
    [design, signal],
  )
  const yRange = useHeldRange(padRange(extentOf(signal.x) ?? [-2, 2], 0.04))
  const buildResponse = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '|H(f)| (dB)', x: response.f, y: response.db, colour: t.tab0 }])], {
        figure: fig,
        x: { label: 'frequency (Hz)', limits: [0, fs / 2] },
        y: { label: 'gain (dB)', limits: [-100, 5] },
      }),
    [response, fs, t],
  )
  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'input', x: signal.t, y: signal.x, colour: t.muted, width: 1 },
            { name: 'lfilter (causal)', x: signal.t, y: out.causal, colour: t.tab1 },
            ...(values.zero ? [{ name: 'filtfilt (zero phase)', x: signal.t, y: out.zero, colour: t.tab2 }] : []),
            { name: '5 Hz tone', x: signal.t, y: signal.clean, colour: t.fg, dash: 'dashed' as const },
          ]),
        ],
        { figure: fig, x: { label: 'time (s)', limits: [0, 1] }, y: { label: 'signal', limits: yRange } },
      ),
    [signal, out, values.zero, yRange, t],
  )
  const counts = design.kind === 'fir' ? [design.b.length, 1] : design.counts
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Low-pass filters and zero-phase filtering"
      purpose="Filtering once delays the output (lfilter's curve lags the 5 Hz tone); filtering forwards and backwards cancels the delay at the cost of squaring the magnitude response."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · design" columns={2}>
            <Select label="family" value={family} options={FAMILIES} onChange={(v) => set({ family: v })} />
            <NumberField
              label="order (FIR: taps / 8)"
              value={order}
              onChange={(v) => set({ order: v })}
              min={1}
              max={10}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · reveal">
            <Toggle label="filtfilt (zero phase)" value={values.zero} onChange={(v) => set({ zero: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'cutoff', value: `${cutoff.toFixed(1)} Hz` },
        { label: 'coefficients b, a', value: `${counts[0]}, ${counts[1]}` },
      ]}
      caption="omai-engine butter, cheby1, cheby2 (run as second-order sections) and firwin at fs = 500 Hz; the input is a 5 Hz tone plus a 0.5-amplitude 80 Hz tone and white noise. Drag the cutoff line on the response; raise the order and watch the causal output's lag grow while the zero-phase one stays on the tone."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart
          aspect={720 / 210}
          narrowAspect={1.6}
          build={buildResponse}
          overlay={
            <DraggableLine
              axis="x"
              value={cutoff}
              onChange={(v) => set({ cutoff: v })}
              min={5}
              max={200}
              step={0.5}
              label="cutoff"
            />
          }
        />
        <ResponsiveChart aspect={720 / 270} narrowAspect={1.3} build={buildSignal} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Wavelet scalogram.

type ScalogramSignal = 'switch' | 'chirp' | 'impulse'
const SIGNALS: { value: ScalogramSignal; label: string }[] = [
  { value: 'switch', label: '5 Hz then 25 Hz' },
  { value: 'chirp', label: 'chirp 2 → 40 Hz' },
  { value: 'impulse', label: '8 Hz tone + impulse' },
]
const FREQS = Array.from({ length: 60 }, (_, i) => 1 + i)

export function ScalogramSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ which: 'switch' as ScalogramSignal, omega0: 6 })
  const { which, omega0 } = values
  const fs = 200
  const n = 800
  const tt = useMemo(() => times(n, fs), [])
  const x = useMemo(() => {
    if (which === 'chirp') return linearChirp(tt, 2, n / fs, 40)
    if (which === 'impulse') return tt.map((s, i) => (i === 400 ? 10 : 0) + Math.sin(2 * Math.PI * 8 * s))
    return tt.map((s) => (s < 2 ? Math.sin(2 * Math.PI * 5 * s) : Math.sin(2 * Math.PI * 25 * s)))
  }, [which, tt])
  const z = useMemo(() => {
    // Complex Morlet π^(−1/2) e^(−t²/2) e^(iω₀t) is cmor2-(ω₀/2π); scale a = (ω₀/2π) fs / f centres it on f.
    const c = omega0 / (2 * Math.PI)
    const w = cwt(
      x,
      FREQS.map((f) => (c * fs) / f),
      `cmor2-${c.toFixed(6)}`,
      1 / fs,
    )
    return rowsOf(absComplex(w.coefficients))
  }, [x, omega0])
  const xRange = useHeldRange(padRange(extentOf(x) ?? [-1, 1], 0.05), which)
  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'x(t)', x: tt, y: x, colour: t.tab0 }])], {
        figure: fig,
        x: { label: 'time (s)', limits: [0, n / fs] },
        y: { label: 'x', limits: xRange },
      }),
    [tt, x, xRange, t],
  )
  const buildScalogram = useCallback(
    (fig: Figure) =>
      cartesian([heatmap(z, { x: tt, y: FREQS, smooth: 'cells', ramp: 'blues', label: '|W|' })], {
        figure: fig,
        x: { label: 'time (s)', limits: [0, n / fs] },
        y: { label: 'frequency (Hz)', limits: [1, 60] },
      }),
    [z, tt],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Morlet wavelet scalogram"
      purpose="A wavelet transform uses short windows at high frequencies and long ones at low frequencies, so it locates the frequency switch and the impulse in time while resolving low frequencies finely; ω₀ trades time for frequency resolution."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · signal">
            <Select label="signal" value={which} options={SIGNALS} onChange={(v) => set({ which: v })} />
          </ControlPanel>
          <ControlPanel title="2 · wavelet">
            <NumberField
              label="Morlet ω₀ (centre frequency)"
              value={omega0}
              onChange={(v) => set({ omega0: v })}
              min={3}
              max={16}
              step={0.1}
            />
          </ControlPanel>
        </div>
      }
      caption="omai-engine cwt with the complex Morlet wavelet cmor2-(ω₀/2π) at frequencies 1, 2, …, 60 Hz, fs = 200 Hz. Pick the impulse: its cone narrows towards high frequencies. Raise ω₀: the bands sharpen in frequency and spread in time."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 160} narrowAspect={2} build={buildSignal} group="scalogram" />
        <ResponsiveChart aspect={720 / 360} narrowAspect={1.2} build={buildScalogram} group="scalogram" />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. EMD sifting, step by step.

const SIFTS = 12

export function SiftSpecimen() {
  const t = useTokens()
  const x = useMemo(
    () => times(512, 512).map((s) => Math.sin(2 * Math.PI * 30 * s) + 1.2 * Math.sin(2 * Math.PI * 4 * s) + s),
    [],
  )
  const frames = useMemo(() => siftTrace(x, SIFTS), [x])
  const playback = usePlayback(frames.length, { fps: 60 })
  const at = Math.min(playback.frame, frames.length - 1)
  const s = frames[at] ?? frames[0]
  const idx = useMemo(() => x.map((_, i) => i), [x])
  const yRange = useMemo(
    () => padRange(extentOf(frames.flatMap((f) => [...f.h, ...f.upper, ...f.lower])) ?? [-3, 3], 0.05),
    [frames],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            s === undefined || at === 0
              ? [{ name: 'h', x: idx, y: s?.h ?? x, colour: t.tab0 }]
              : [
                  { name: 'h before', x: idx, y: s.before, colour: t.tab0 },
                  { name: 'upper envelope', x: idx, y: s.upper, colour: t.tab1, dash: 'dashed' as const },
                  { name: 'lower envelope', x: idx, y: s.lower, colour: t.tab2, dash: 'dashed' as const },
                  { name: 'mean', x: idx, y: s.mean, colour: t.fg },
                ],
          ),
        ],
        { figure: fig, x: { label: 'sample', limits: [0, x.length - 1] }, y: { label: 'value', limits: yRange } },
      ),
    [s, at, idx, x, yRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sifting one intrinsic mode function"
      purpose="Each sift fits cubic splines through the maxima and minima and subtracts their mean; after a few sifts the mean is near zero and h is the fastest oscillation, the first IMF."
      controls={<Player controller={playback} stamp={(k) => `sift ${k}`} />}
      playback={playback}
      readouts={[
        { label: 'maxima', value: String(s?.maxima ?? 0) },
        { label: 'minima', value: String(s?.minima ?? 0) },
        {
          label: 'max |mean|',
          value: s !== undefined && s.mean.length ? Math.max(...s.mean.map(Math.abs)).toFixed(4) : '—',
        },
      ]}
      caption="omai-engine emdAlgorithm on sin(2π·30t) + 1.2 sin(2π·4t) + t, twelve fixed sifts (fixedSiftStop), with the envelopes read from its trace. Sift 0 is the signal; play to watch the envelopes' mean (ink) flatten towards zero as the slow tone and the trend are removed."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
