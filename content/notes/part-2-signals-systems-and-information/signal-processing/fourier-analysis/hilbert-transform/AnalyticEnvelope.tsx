import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { hilbert, instantaneousFrequency } from 'omai-engine/signal'
import { absComplex, toFlat } from 'omai-engine/tensor'

const FS = 1000
const N = 1024
const T = Array.from({ length: N }, (_, n) => n / FS)
const T_INNER = T.slice(1)

/**
 * The analytic signal via the FFT (omai's `hilbert`): keep DC and Nyquist, double the positive frequencies, zero the
 * negative ones, and invert (Marple 1999). Its imaginary part is the Hilbert transform of x.
 */

/** An amplitude-modulated tone; its envelope and instantaneous frequency recovered from the analytic signal. */
export function AnalyticEnvelope() {
  const tk = useTokens()
  const { values, set } = useParams({ carrier: 60, modulation: 4, depth: 0.6 })

  const r = useMemo(() => {
    const envelope = T.map((t) => 1 + values.depth * Math.cos(2 * Math.PI * values.modulation * t))
    const x = T.map((t, n) => envelope[n] * Math.cos(2 * Math.PI * values.carrier * t))
    const magnitude = toFlat(absComplex(hilbert(x)))
    // Instantaneous frequency: the derivative of the unwrapped phase of the analytic signal, in Hz.
    const freq = toFlat(instantaneousFrequency(x, FS))
    // Ignore the edges, where the FFT's circularity distorts the estimate.
    const inner = magnitude.slice(100, N - 100).map((m, i) => Math.abs(m - envelope[i + 100]))
    return { x, envelope, magnitude, freq, err: Math.max(...inner) }
  }, [values.carrier, values.modulation, values.depth])

  const signal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'x(t)', x: T, y: r.x, colour: tk.tab0 },
            { name: '|analytic signal|', x: T, y: r.magnitude, colour: tk.tab1 },
            { name: 'true envelope', x: T, y: r.envelope, colour: tk.tab2, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 't (s)', limits: [0, N / FS] }, y: { label: 'amplitude', limits: [-2.1, 2.1] } },
      ),
    [r, tk],
  )
  const frequency = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'instantaneous frequency', x: T_INNER, y: r.freq, colour: tk.tab1 }])], {
        figure: fig,
        x: { label: 't (s)', limits: [0, N / FS] },
        y: { label: 'Hz', limits: [0, 250] },
      }),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Envelope and instantaneous frequency"
      caption="An amplitude-modulated tone and its analytic signal, computed with the FFT. The magnitude of the analytic signal traces the envelope and the derivative of its phase gives the instantaneous frequency, here the carrier. They match to about 1% away from the ends of the segment, where the FFT's circularity distorts them. Once the modulation frequency exceeds the carrier, the lower sideband crosses zero frequency and the envelope estimate breaks down."
      controls={
        <>
          <NumberField
            label="carrier (Hz)"
            value={values.carrier}
            onChange={(v) => set({ carrier: v })}
            min={20}
            max={200}
            step={5}
            integer
          />
          <NumberField
            label="modulation (Hz)"
            value={values.modulation}
            onChange={(v) => set({ modulation: v })}
            min={1}
            max={80}
            step={0.5}
          />
          <NumberField
            label="modulation depth"
            value={values.depth}
            onChange={(v) => set({ depth: v })}
            min={0}
            max={1}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'max envelope error (interior)', value: formatNumber(r.err) },
        { label: 'carrier', value: `${values.carrier} Hz` },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.5} build={signal} />
        <ResponsiveChart aspect={720 / 160} narrowAspect={2.4} build={frequency} />
      </div>
    </FigureFrame>
  )
}
