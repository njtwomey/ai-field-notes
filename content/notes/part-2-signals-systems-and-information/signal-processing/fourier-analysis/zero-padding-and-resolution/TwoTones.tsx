import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { rfft, rfftfreq } from 'omai-engine/numerics/fourier'
import { frequencyResolution } from 'omai-engine/signal'
import { absComplex, toFlat } from 'omai-engine/tensor'

/** An axis range that grows with the data and never shrinks (restarting when `key` changes). */
function useHeld(values: readonly number[], key = ''): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

const FS = 1000
const F1 = 100

/** |X[k]|, k = 0..size/2, of x zero-padded to `size` samples. */
const magnitudeSpectrum = (x: number[], size: number) => toFlat(absComplex(rfft(x, size)))
/** The frequencies in Hz of the one-sided bins of a `size`-point DFT. */
const binFrequencies = (size: number) => toFlat(rfftfreq(size, 1 / FS))

/**
 * Two tones Δf apart, observed for N samples. Zero-padding samples the same DTFT more finely; only a longer
 * observation separates the peaks.
 */
export function TwoTones() {
  const tk = useTokens()
  const { values, set } = useParams({ n: 100, df: 5, pad: 1 })

  const r = useMemo(() => {
    const x = Array.from({ length: values.n }, (_, k) => {
      const t = k / FS
      return Math.cos(2 * Math.PI * F1 * t) + Math.cos(2 * Math.PI * (F1 + values.df) * t + 1)
    })
    const size = 2 ** Math.ceil(Math.log2(values.n * values.pad))
    const mag = magnitudeSpectrum(x, size).map((m) => m / values.n)
    // A reference curve: the same signal padded 64 times, i.e. essentially the DTFT.
    const denseSize = 2 ** Math.ceil(Math.log2(values.n * 64))
    const dense = magnitudeSpectrum(x, denseSize).map((m) => m / values.n)
    return {
      mag,
      freqs: binFrequencies(size),
      dense,
      denseFreqs: binFrequencies(denseSize),
      ...frequencyResolution(values.n, FS, size),
    }
  }, [values.n, values.df, values.pad])

  const { dtft, dft } = useMemo(() => {
    const view = (freqs: number[], ys: number[]) => {
      const keep = freqs.map((f, i) => [f, ys[i]] as const).filter(([f]) => f >= 60 && f <= 160)
      return { x: keep.map(([f]) => f), y: keep.map(([, v]) => v) }
    }
    return { dtft: view(r.denseFreqs, r.dense), dft: view(r.freqs, r.mag) }
  }, [r])
  const resolution = r.resolution
  const yRange = useHeld([0, ...dtft.y, ...dft.y])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'DTFT of the $N$ samples', x: dtft.x, y: dtft.y, colour: tk.tab0 }]),
          points([{ name: 'DFT bins after padding', x: dft.x, y: dft.y, colour: tk.fg }]),
        ],
        { figure: fig, x: { label: 'frequency (Hz)', limits: [60, 160] }, y: { label: 'magnitude', limits: yRange } },
      ),
    [dtft, dft, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Zero-padding is not resolution"
      caption="Two cosines, at 100 Hz and $100 + \Delta f$ Hz, sampled at 1 kHz for $N$ samples. The line is the DTFT of those $N$ samples; the points are the DFT after padding with zeros. More padding puts more points on the same curve. Only a longer observation, larger $N$, narrows the peaks enough to separate the tones, roughly once $\Delta f$ exceeds $f_s/N$."
      controls={
        <>
          <NumberField
            label="samples $N$"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={40}
            max={400}
            step={20}
            integer
            format={(v) => String(v)}
          />
          <NumberField
            label="tone spacing $\Delta f$ (Hz)"
            value={values.df}
            onChange={(v) => set({ df: v })}
            min={1}
            max={30}
            step={0.5}
          />
          <NumberField
            label="zero-padding factor"
            value={values.pad}
            onChange={(v) => set({ pad: v })}
            min={1}
            max={16}
            step={1}
            integer
            format={(v) => `${v}×`}
          />
        </>
      }
      readouts={[
        { label: 'resolution $f_s/N$', value: `${formatNumber(resolution)} Hz` },
        { label: 'bin spacing', value: `${formatNumber(r.binSpacing)} Hz` },
        { label: '$\\Delta f$ vs $f_s/N$', value: values.df >= resolution ? 'separable' : 'too close' },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
