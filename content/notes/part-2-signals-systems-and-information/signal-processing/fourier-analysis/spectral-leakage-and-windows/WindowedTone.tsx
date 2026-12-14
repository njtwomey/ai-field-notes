import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { rfft } from 'omai-engine/numerics/fourier'
import { getWindow } from 'omai-engine/signal'
import { absComplex, toFlat } from 'omai-engine/tensor'

const N = 64
const PAD = 1024
type Taper = 'rectangular' | 'hann' | 'hamming' | 'blackman' | 'kaiser'
const TAPERS: { value: Taper; label: string }[] = [
  { value: 'rectangular', label: 'rectangular' },
  { value: 'hann', label: 'Hann' },
  { value: 'hamming', label: 'Hamming' },
  { value: 'blackman', label: 'Blackman' },
  { value: 'kaiser', label: 'Kaiser $\\beta = 8.6$' },
]
const FINE = Array.from({ length: PAD / 2 + 1 }, (_, k) => (k * N) / PAD)
const BINS = Array.from({ length: N / 2 + 1 }, (_, k) => k)
const SAMPLES = Array.from({ length: N }, (_, n) => n)

/** Measured for N = 64 periodic windows (see the note's table). */
const PROPERTIES: Record<Taper, { lobe: number; sidelobe: number; scallop: number; enbw: number }> = {
  rectangular: { lobe: 2, sidelobe: -13.3, scallop: 3.92, enbw: 1.0 },
  hann: { lobe: 4, sidelobe: -31.5, scallop: 1.42, enbw: 1.5 },
  hamming: { lobe: 4, sidelobe: -42.4, scallop: 1.75, enbw: 1.36 },
  blackman: { lobe: 6, sidelobe: -58.1, scallop: 1.1, enbw: 1.73 },
  kaiser: { lobe: 5.83, sidelobe: -63.4, scallop: 1.11, enbw: 1.72 },
}

/** Periodic (DFT-even) window of length N; Kaiser with β = 8.6. */
const taper = (name: Taper) => toFlat(getWindow(name === 'kaiser' ? ['kaiser', 8.6] : name, N, true))

/** |X[k]|, k = 0..size/2, of x zero-padded to `size` samples. */
const magnitudeSpectrum = (x: number[], size: number) => toFlat(absComplex(rfft(x, size)))
/** Decibels, 20 log₁₀ of a magnitude, floored at −120 dB. */
const db = (m: number) => Math.max(-120, 20 * Math.log10(Math.max(m, 1e-300)))

/**
 * A tone at a chosen frequency, in DFT bins, analysed with a 64-point window. Off-bin frequencies spread energy into
 * every bin; the window trades main-lobe width against sidelobe level.
 */
export function WindowedTone() {
  const tk = useTokens()
  const { values, set } = useParams({ taper: 'rectangular' as Taper, bin: 10.5 })
  const { taper: name, bin } = values

  const r = useMemo(() => {
    const w = taper(name)
    const sum = w.reduce((s, v) => s + v, 0)
    const x = Array.from({ length: N }, (_, n) => Math.cos((2 * Math.PI * bin * n) / N) * w[n])
    // Scale so a tone exactly on a bin reads 0 dB: the coherent gain of a cosine is sum(w)/2.
    const spectrum = magnitudeSpectrum(x, PAD).map((m) => db(m / (sum / 2)))
    const coarse = magnitudeSpectrum(x, N).map((m) => db(m / (sum / 2)))
    return { w, spectrum, coarse, peak: Math.max(...coarse) }
  }, [name, bin])

  const props = PROPERTIES[name]
  const snap = (v: number) => Number((Math.round(v / 0.05) * 0.05).toFixed(2))

  const spectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'DTFT of the windowed tone', x: FINE, y: r.spectrum, colour: tk.tab0 }]),
          points([{ name: '64-point DFT bins', x: BINS, y: r.coarse, colour: tk.fg }]),
        ],
        { figure: fig, x: { label: 'frequency (bins)', limits: [0, 32] }, y: { label: 'dB', limits: [-120, 5] } },
      ),
    [r, tk],
  )
  const time = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'window', x: SAMPLES, y: Array.from(r.w), colour: tk.tab1 }])], {
        figure: fig,
        x: { label: '$n$', limits: [0, N - 1] },
        y: { label: '$w[n]$', limits: [0, 1.05] },
      }),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Leakage and windows"
      caption="A cosine analysed with 64 samples. When its frequency falls exactly on a bin, the DFT (points) shows one clean line; anywhere between bins, the window's own spectrum (line) is sampled off its peak and energy leaks into every bin. Tapered windows push the far leakage down by tens of decibels at the price of a wider main lobe. Drag the tone or use the slider."
      controls={
        <>
          <Select
            width="auto"
            label="window"
            value={values.taper}
            options={TAPERS}
            onChange={(v) => set({ taper: v })}
          />
          <NumberField
            label="tone frequency (bins)"
            value={values.bin}
            onChange={(v) => set({ bin: v })}
            min={2}
            max={28}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'main lobe (null to null)', value: `${formatNumber(props.lobe)} bins` },
        { label: 'peak sidelobe', value: `${props.sidelobe} dB` },
        { label: 'scalloping loss', value: `${props.scallop} dB` },
        { label: 'ENBW', value: `${props.enbw} bins` },
        { label: 'largest bin now', value: `${formatNumber(r.peak)} dB` },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / 280}
          narrowAspect={1.4}
          build={spectrum}
          overlay={
            <DraggableLine
              colour={tk.tab2}
              axis="x"
              value={values.bin}
              onChange={(v) => set({ bin: snap(v) })}
              min={2}
              max={28}
              step={0.05}
              label="tone"
            />
          }
        />
        <ResponsiveChart aspect={720 / 140} narrowAspect={2.8} build={time} />
      </div>
    </FigureFrame>
  )
}
