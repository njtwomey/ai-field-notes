import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { rfft } from 'omai-engine/numerics/fourier'
import { getWindow } from 'omai-engine/signal'
import { absComplex, toFlat } from 'omai-engine/tensor'
import { morletCwt } from '../_shared/wavelets'

/** Decibels, 20 log₁₀ of a magnitude, floored so zeros stay finite. */
const db = (magnitude: number, floor: number) => Math.max(floor, 20 * Math.log10(Math.max(magnitude, 1e-300)))

/**
 * Short-time Fourier transform magnitudes: Hann-windowed frames of `size` samples every `hop` samples, padded to `nfft`.
 * Returns frames × (nfft/2 + 1) magnitudes and the frame centres in samples.
 */
function stft(x: ArrayLike<number>, size: number, hop: number, nfft: number) {
  const w = toFlat(getWindow('hann', size))
  const frames: number[][] = []
  const centres: number[] = []
  for (let start = 0; start + size <= x.length; start += hop) {
    const frame = Float64Array.from(w, (wi, i) => x[start + i] * wi)
    frames.push(toFlat(absComplex(rfft(frame, nfft))))
    centres.push(start + size / 2)
  }
  return { frames, centres }
}

const FS = 1000
const N = 1024
const FLOOR = 40
const COLUMN_STEP = 4
// 64 frequencies spaced evenly in log₂ f from 5 Hz to 400 Hz.
const LOG2_F = Array.from({ length: 64 }, (_, i) => Math.log2(5) + ((Math.log2(400) - Math.log2(5)) * i) / 63)
const FREQS = LOG2_F.map((v) => 2 ** v)

// A 20 Hz tone throughout, a 250 Hz burst 12 ms wide at 0.3 s, a click at 0.7 s, and a 90 Hz tone after 0.5 s.
const SIGNAL = (() => {
  const x = new Float64Array(N)
  for (let n = 0; n < N; n++) {
    const t = n / FS
    x[n] = Math.cos(2 * Math.PI * 20 * t)
    x[n] += 1.5 * Math.exp(-(((t - 0.3) / 0.006) ** 2)) * Math.cos(2 * Math.PI * 250 * t)
    if (t > 0.5) x[n] += 0.8 * Math.cos(2 * Math.PI * 90 * t)
  }
  x[Math.round(0.7 * FS)] += 6
  return x
})()

/**
 * A scalogram uses a window that shrinks as frequency rises, so it resolves low tones finely in frequency and high-
 * frequency events finely in time. A spectrogram uses one window for every frequency.
 */
export function ScalogramVsSpectrogram() {
  const { values, set } = useParams({ omega0: 6, exponent: 7 })
  const size = 2 ** values.exponent

  const cwt = useMemo(() => {
    const rows = morletCwt(SIGNAL, FS, FREQS, values.omega0)
    const cols = Array.from({ length: N / COLUMN_STEP }, (_, i) => i * COLUMN_STEP)
    let peak = 0
    for (const row of rows) for (const i of cols) peak = Math.max(peak, row[i])
    return {
      times: cols.map((i) => i / FS),
      z: rows.map((row) => cols.map((i) => db(row[i] / peak, -FLOOR))),
    }
  }, [values.omega0])

  const spec = useMemo(() => {
    const { frames, centres } = stft(SIGNAL, size, Math.max(2, size / 8), Math.max(size, 256))
    const nfft = Math.max(size, 256)
    const bins = Array.from({ length: nfft / 2 + 1 }, (_, k) => (k * FS) / nfft).filter((f) => f <= 400)
    const peak = Math.max(...frames.map((f) => Math.max(...f)))
    return {
      times: centres.map((c) => c / FS),
      freqs: bins,
      z: bins.map((_, k) => frames.map((f) => db(f[k] / peak, -FLOOR))),
    }
  }, [size])

  // Morlet in time: the Gaussian envelope has σ = a seconds with a = ω₀/(2πf); in frequency, σ = 1/(2πa) Hz.
  const sigmaT100 = (1000 * values.omega0) / (2 * Math.PI * 100)
  const sigmaF100 = 100 / values.omega0

  const scalogram = useMemo(
    () =>
      heatmap(cwt.z, {
        x: cwt.times,
        y: LOG2_F,
        range: [-FLOOR, 0],
        smooth: 'cells',
        ramp: palette.sequential,
        label: 'dB',
      }),
    [cwt],
  )
  const spectrogram = useMemo(
    () =>
      heatmap(spec.z, {
        x: spec.times,
        y: spec.freqs,
        range: [-FLOOR, 0],
        smooth: 'cells',
        ramp: palette.sequential,
        label: 'dB',
      }),
    [spec],
  )
  const buildScalogram = useCallback(
    (fig: Figure) =>
      cartesian([scalogram], { figure: fig, x: { label: 'time (s)' }, y: { label: '$\\log_2$ frequency (Hz)' } }),
    [scalogram],
  )
  const buildSpectrogram = useCallback(
    (fig: Figure) =>
      cartesian([spectrogram], { figure: fig, x: { label: 'time (s)' }, y: { label: 'frequency (Hz)' } }),
    [spectrogram],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Scalogram against spectrogram"
      caption="A 20 Hz tone throughout, a 250 Hz burst 12 ms wide at 0.3 s, a click at 0.7 s, and a 90 Hz tone from 0.5 s, sampled at 1 kHz. Left: the Morlet scalogram on a logarithmic frequency axis. Right: a Hann spectrogram on a linear axis, up to 400 Hz. The wavelet's time window shrinks as frequency rises, so the burst and click stay sharp in time while the 20 Hz tone stays sharp in frequency. The spectrogram's single window must choose one. Raising $\omega_0$ lengthens every wavelet and moves the scalogram toward sharper frequency and blurrier time."
      controls={
        <>
          <NumberField
            label="Morlet $\omega_0$"
            value={values.omega0}
            onChange={(v) => set({ omega0: v })}
            min={4}
            max={16}
            step={1}
            integer
          />
          <NumberField
            label="spectrogram window (samples)"
            value={values.exponent}
            onChange={(v) => set({ exponent: v })}
            min={5}
            max={9}
            step={1}
            integer
            format={(v) => String(2 ** v)}
            draftText={(v) => String(2 ** v)}
            parse={(s) => {
              const n = Number(s)
              return s.trim() === '' || !Number.isFinite(n) || n <= 0 ? null : Math.round(Math.log2(n))
            }}
          />
        </>
      }
      readouts={[
        { label: 'wavelet $\\sigma_t$ at 100 Hz', value: `${formatNumber(sigmaT100)} ms` },
        { label: 'wavelet $\\sigma_f$ at 100 Hz', value: `${formatNumber(sigmaF100)} Hz` },
        { label: 'spectrogram window', value: `${formatNumber((1000 * size) / FS)} ms` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <div className="min-w-0 space-y-1">
          <div className="text-center text-xs text-muted-foreground">Morlet scalogram (dB)</div>
          <ResponsiveChart aspect={1.05} build={buildScalogram} />
        </div>
        <div className="min-w-0 space-y-1">
          <div className="text-center text-xs text-muted-foreground">Hann spectrogram (dB)</div>
          <ResponsiveChart aspect={1.05} build={buildSpectrogram} />
        </div>
      </div>
    </FigureFrame>
  )
}
