import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fft } from 'omai-engine/numerics/fourier'
import { getWindow } from 'omai-engine/signal'
import { absComplex, toFlat } from 'omai-engine/tensor'

type Shape = 'gaussian' | 'hann' | 'blackman'

const SHAPES: { value: Shape; label: string }[] = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'hann', label: 'Hann' },
  { value: 'blackman', label: 'Blackman' },
]

const FS = 1000
const LENGTH = 1024
const NFFT = 16384
const BOUND = 1 / (4 * Math.PI)

/** Window samples centred in LENGTH, for width parameter s (ms): Gaussian σ = s; Hann and Blackman span 6s. */
function makeWindow(shape: Shape, s: number): Float64Array {
  // Symmetric windows; the Gaussian is centred on (LENGTH − 1)/2 with σ = s ms in samples.
  if (shape === 'gaussian') return Float64Array.from(toFlat(getWindow(['gaussian', (s / 1000) * FS], LENGTH, false)))
  const w = new Float64Array(LENGTH)
  const span = Math.min(LENGTH, Math.round((6 * s * FS) / 1000))
  const core = toFlat(getWindow(shape, span, false))
  const start = Math.floor((LENGTH - span) / 2)
  w.set(core, start)
  return w
}

/**
 * The spread of a window in time and in frequency, each measured as the standard deviation of its normalised energy
 * density. Their product is at least 1/(4π), with equality only for the Gaussian.
 */
export function GaborBox() {
  const tokens = useTokens()
  const { values, set } = useParams({ shape: 'gaussian' as Shape, width: 20 })

  const r = useMemo(() => {
    const w = makeWindow(values.shape, values.width)
    const mid = (LENGTH - 1) / 2
    const energy = w.reduce((a, v) => a + v * v, 0)
    const sigmaT = Math.sqrt(w.reduce((a, v, i) => a + ((i - mid) / FS) ** 2 * v * v, 0) / energy)
    const padded = new Float64Array(NFFT)
    padded.set(w)
    const power = toFlat(absComplex(fft(padded))).map((m) => m * m)
    const freq = (k: number) => ((k <= NFFT / 2 ? k : k - NFFT) * FS) / NFFT
    const total = power.reduce((a, v) => a + v, 0)
    const sigmaF = Math.sqrt(power.reduce((a, v, k) => a + freq(k) ** 2 * v, 0) / total)
    const peak = Math.sqrt(Math.max(...power))
    const timeX = Array.from(w, (_, i) => ((i - mid) / FS) * 1000)
    // Show ±6σ_f of the spectrum at 601 points, each read from the nearest FFT bin.
    const span = Math.max(6 * sigmaF, 4)
    const specF = Array.from({ length: 601 }, (_, i) => -span + (2 * span * i) / 600)
    const bin = (f: number) => (Math.round((f * NFFT) / FS) + NFFT) % NFFT
    return {
      time: { x: timeX, y: Array.from(w) },
      spec: { x: specF, y: specF.map((f) => Math.sqrt(power[bin(f)]) / peak) },
      timeSpan: Math.min(512, 3.5 * values.width),
      freqSpan: span,
      sigmaT,
      sigmaF,
    }
  }, [values.shape, values.width])

  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '$w(t)$', ...r.time, colour: tokens.tab0, area: true }])], {
        figure: fig,
        x: { label: 'time (ms)', limits: [-r.timeSpan, r.timeSpan] },
        y: { label: 'amplitude', limits: [0, 1.05] },
      }),
    [r, tokens],
  )
  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '$|W(f)|$', ...r.spec, colour: tokens.tab1, area: true }])], {
        figure: fig,
        x: { label: 'frequency (Hz)', limits: [-r.freqSpan, r.freqSpan] },
        y: { label: 'relative magnitude', limits: [0, 1.05] },
      }),
    [r, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A window cannot be narrow in time and frequency at once"
      caption="Left: the window in time. Right: its magnitude spectrum. The readouts measure each spread as the standard deviation of the normalised energy, $|w(t)|^2$ in time and $|W(f)|^2$ in frequency. Narrowing the window in time widens it in frequency, and the product $\sigma_t \sigma_f$ never falls below $1/(4\pi) \approx 0.0796$. The Gaussian meets the bound exactly at every width; Hann and Blackman windows, shown spanning six widths, come within a few per cent."
      controls={
        <>
          <Choice label="window" value={values.shape} onChange={(v) => set({ shape: v })} options={SHAPES} />
          <NumberField
            label="width (ms)"
            value={values.width}
            onChange={(v) => set({ width: v })}
            min={4}
            max={80}
            step={1}
            integer
            format={(v) => `${v} ms`}
          />
        </>
      }
      readouts={[
        { label: '$\\sigma_t$', value: `${formatNumber(1000 * r.sigmaT)} ms` },
        { label: '$\\sigma_f$', value: `${formatNumber(r.sigmaF)} Hz` },
        { label: '$\\sigma_t \\sigma_f$', value: formatNumber(r.sigmaT * r.sigmaF) },
        { label: 'ratio to $1/(4\\pi)$', value: formatNumber((r.sigmaT * r.sigmaF) / BOUND) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.4} build={buildTime} />
        <ResponsiveChart className="min-w-0" aspect={1.4} build={buildSpectrum} />
      </div>
    </FigureFrame>
  )
}
