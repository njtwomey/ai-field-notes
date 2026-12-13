import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { magnitudeSpectrum } from '../_shared/audio'
import { audio } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'

/** An axis range that grows with the data and never shrinks (restarting when `key` changes). */
function useHeld(values: readonly number[], key = ''): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** Decibels, 20 log₁₀ of a magnitude, floored at `floor` dB. */
const db = (m: number, floor: number) => Math.max(floor, 20 * Math.log10(Math.max(m, 1e-300)))

const FS = 16000
const ORDER = 4
const LENGTH = 1024 // 64 ms of impulse response
const NFFT = 4096

/** The equivalent rectangular bandwidth 24.7 (1 + 4.37 f / 1000) Hz. */
const erb = (f: number) => toFlat(audio.erbBandwidth([f]))[0] ?? NaN

/** Impulse response t^{n−1} e^{−2π b t} cos(2π f_c t), with b = 1.019 ERB(f_c), normalised to unit peak gain later. */
const gammatone = (fc: number): number[] => audio.gammatone(fc, 'fir', { fs: FS, order: ORDER, numtaps: LENGTH }).b

/**
 * A gammatone filter bank with centres equally spaced in ERB number, and one filter's impulse response. Responses are
 * computed from the sampled impulse responses and normalised to 0 dB peak.
 */
export function GammatoneBank() {
  const tk = useTokens()
  const { values, set } = useParams({ count: 16, probe: 1000 })

  const r = useMemo(() => {
    const centres = toFlat(audio.erbSpace(100, 6000, values.count))
    const freqs = Array.from({ length: NFFT / 2 + 1 }, (_, k) => (k * FS) / NFFT)
    const responses = centres.map((fc) => {
      const mag = magnitudeSpectrum(gammatone(fc), NFFT)
      const peak = Math.max(...mag)
      return Array.from(mag, (m) => db(m / peak, -60))
    })
    const ir = gammatone(values.probe)
    const irPeak = Math.max(...ir.map(Math.abs))
    return { centres, freqs, responses, ir: ir.map((v) => v / irPeak) }
  }, [values.count, values.probe])

  const t = useMemo(() => r.ir.map((_, i) => (1000 * i) / FS), [r])
  const irRange = useHeld(r.ir)

  const bankChart = useCallback(
    (fig: Figure) => {
      const last = r.responses.length - 1
      const others: Curve[] = r.responses
        .slice(1, -1)
        .map((y) => ({ name: 'other filters', x: r.freqs, y, colour: tk.muted, width: 1, opacity: 0.7 }))
      const ends: Curve[] = [0, last].map((i) => ({
        name: `$f_c$ = ${Math.round(r.centres[i])} Hz`,
        x: r.freqs,
        y: r.responses[i],
        colour: i === 0 ? tk.tab0 : tk.tab1,
      }))
      return cartesian([lines([...others, ...ends])], {
        figure: fig,
        x: { label: 'frequency (Hz)', limits: [0, 7000] },
        y: { label: 'gain (dB)', limits: [-60, 3] },
      })
    },
    [r, tk],
  )
  const impulseChart = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: `impulse response, $f_c$ = ${values.probe} Hz`, x: t, y: r.ir, colour: tk.tab2 }])], {
        figure: fig,
        x: { label: 'time (ms)', limits: [0, 30] },
        y: { label: 'normalised amplitude', limits: irRange },
      }),
    [r, t, values.probe, irRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A gammatone filter bank"
      caption="Fourth-order gammatone filters with bandwidth parameter $b = 1.019\, \mathrm{ERB}(f_c)$, centred at frequencies equally spaced in ERB number between 100 Hz and 6 kHz, each normalised to 0 dB at its peak. The filters are narrow and densely packed at low frequencies, wide at high ones, like the cochlea's. Right: one filter's impulse response, a tone at $f_c$ inside a gamma-distribution envelope that rises and then decays; low-frequency filters ring for longer."
      controls={
        <>
          <NumberField
            label="number of filters"
            value={values.count}
            onChange={(v) => set({ count: v })}
            min={4}
            max={48}
            step={1}
            integer
          />
          <NumberField
            label="impulse-response $f_c$ (Hz)"
            value={values.probe}
            onChange={(v) => set({ probe: v })}
            min={100}
            max={6000}
            step={50}
            integer
          />
        </>
      }
      readouts={[
        { label: 'ERB at probe', value: `${formatNumber(erb(values.probe))} Hz` },
        { label: '$b$ at probe', value: `${formatNumber(1.019 * erb(values.probe))} Hz` },
        {
          label: 'envelope peak at',
          value: `${formatNumber((1000 * (ORDER - 1)) / (2 * Math.PI * 1.019 * erb(values.probe)))} ms`,
        },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={1.2} build={bankChart} />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={1.2} build={impulseChart} />
      </div>
    </FigureFrame>
  )
}
