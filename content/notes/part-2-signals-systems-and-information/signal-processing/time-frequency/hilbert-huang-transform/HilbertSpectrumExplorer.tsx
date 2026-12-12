import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import { extentOf, type Figure, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { emd } from '../_shared/emd'
import { hilbertSpectrum } from '../_shared/hht'
import { chirp, magnitudeSpectrum } from '../_shared/tf'

const N = 512
const F_MAX = 0.35
const TIME_BINS = 128
const FREQ_BINS = 70
const TIME = Array.from({ length: N }, (_, n) => n)

type SignalName = 'chirp' | 'amfm' | 'wave' | 'close'

const SIGNALS: { value: SignalName; label: string }[] = [
  { value: 'chirp', label: 'chirp + tone' },
  { value: 'amfm', label: 'AM-FM tone' },
  { value: 'wave', label: 'nonlinear wave' },
  { value: 'close', label: 'close tones' },
]

/** A range that only grows while `key` stays the same, and restarts when it changes. */
function useHeldRange(fit: Range, key: string): Range {
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** Test signals, frequencies in cycles per sample. */
function makeSignal(name: SignalName): Float64Array {
  const tau = 2 * Math.PI
  if (name === 'chirp') {
    const c = chirp(N, 1, 0.02, 0.1)
    return Float64Array.from(TIME, (n) => c[n] + 0.6 * Math.cos(tau * 0.25 * n))
  }
  if (name === 'amfm') {
    // Amplitude 1 ± 0.5 over 256 samples; frequency 0.12 ± 0.04 over 128 samples.
    return Float64Array.from(
      TIME,
      (n) =>
        (1 + 0.5 * Math.cos((tau * n) / 256)) *
        Math.cos(tau * 0.12 * n + (0.04 / (1 / 128)) * Math.sin((tau * n) / 128)),
    )
  }
  if (name === 'wave') {
    // A Stokes-like nonlinear wave: sharp crests, flat troughs, one oscillation per period of 32 samples.
    const w = tau / 32
    return Float64Array.from(TIME, (n) => Math.cos(w * n + 0.5 * Math.sin(w * n)))
  }
  return Float64Array.from(TIME, (n) => Math.cos(tau * 0.1 * n) + 0.8 * Math.cos(tau * 0.12 * n))
}

/**
 * The Hilbert spectrum of a signal's IMFs as a heatmap, beside its marginal spectrum and the Fourier amplitude
 * spectrum. Components with drifting frequency stay single lines; a nonlinear wave shows intra-wave modulation.
 */
export function HilbertSpectrumExplorer() {
  const tokens = useTokens()
  const { values, set } = useParams({ signal: 'chirp' as SignalName })

  const r = useMemo(() => {
    const x = makeSignal(values.signal)
    const d = emd(x)
    const hs = hilbertSpectrum(d.imfs, TIME_BINS, FREQ_BINS, F_MAX)
    const peak = Math.max(...hs.z.map((row) => Math.max(...row)))
    // Fourier amplitude spectrum on the same frequency axis, scaled to the marginal spectrum's peak for comparison.
    const mag = magnitudeSpectrum(x, 4096)
    const fourier = hs.freqs.map((f) => mag[Math.round(f * 4096)])
    const mPeak = Math.max(...hs.marginal)
    const fPeak = Math.max(...fourier)
    return {
      x,
      d,
      hs,
      peak,
      marginal: hs.marginal.map((v) => v / mPeak),
      fourier: fourier.map((v) => v / fPeak),
    }
  }, [values.signal])

  const signalRange = useHeldRange(padRange(extentOf(r.x) ?? [-1, 1], 0.05), values.signal)
  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'x', x: TIME, y: Array.from(r.x), colour: tokens.tab0 }])], {
        figure: fig,
        legend: false,
        x: { limits: [0, N - 1] },
        y: { limits: signalRange },
      }),
    [r, signalRange, tokens],
  )
  const spectrum = useMemo(
    () =>
      heatmap(r.hs.z, {
        x: r.hs.times,
        y: r.hs.freqs,
        range: [0, r.peak],
        smooth: 'cells',
        ramp: palette.sequential,
        label: 'amplitude',
      }),
    [r],
  )
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian([spectrum], {
        figure: fig,
        x: { label: 'time (samples)' },
        y: { label: 'frequency (cycles/sample)' },
      }),
    [spectrum],
  )
  const buildMarginal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'marginal h(f)', x: r.hs.freqs, y: r.marginal, colour: tokens.tab0 },
            { name: 'Fourier |X(f)|', x: r.hs.freqs, y: r.fourier, colour: tokens.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'frequency (cycles/sample)', limits: [0, F_MAX] },
          y: { limits: [0, 1.05] },
        },
      ),
    [r, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hilbert spectrum and marginal spectrum"
      caption="Left: the Hilbert spectrum, each IMF's instantaneous amplitude placed at its instantaneous frequency at every sample, summed into cells of 4 samples by 0.005 cycles per sample. Right: the marginal spectrum (the Hilbert spectrum summed over time) against the Fourier amplitude spectrum, both scaled to peak 1. A chirp is a line that climbs; the Fourier spectrum spreads it into a plateau. The nonlinear wave is one IMF whose frequency oscillates within every period, where the Fourier spectrum shows harmonics at 2 and 3 times the fundamental. Two tones only 20% apart are not separated, and the instantaneous frequency of their sum swings at the beat rate."
      controls={<Select label="signal" value={values.signal} onChange={(v) => set({ signal: v })} options={SIGNALS} />}
      readouts={[
        { label: 'IMFs', value: r.d.imfs.length },
        { label: 'peak cell amplitude', value: formatNumber(r.peak) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <div className="min-w-0 space-y-1">
          <div className="text-center text-xs text-muted-foreground">signal</div>
          <ResponsiveChart aspect={720 / 150} narrowAspect={2.4} build={buildSignal} />
        </div>
        <div className="grid gap-4 md:grid-cols-[2fr_1fr]">
          <div className="min-w-0 space-y-1">
            <div className="text-center text-xs text-muted-foreground">Hilbert spectrum H(t, f)</div>
            <ResponsiveChart aspect={1.5} narrowAspect={1.2} build={buildSpectrum} />
          </div>
          <div className="min-w-0 space-y-1">
            <div className="text-center text-xs text-muted-foreground">marginal vs Fourier spectrum</div>
            <ResponsiveChart aspect={0.75} narrowAspect={1.2} build={buildMarginal} />
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}
