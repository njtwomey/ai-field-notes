import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { unwrap } from 'omai-engine/signal'
import { freqz as responseAt } from 'omai-engine/systems'
import { angle, linspace, toFlat } from 'omai-engine/tensor'
import { applyFilter, firLowpass, groupDelay, iirLowpass } from '../_shared/design'

const LENGTH = 400
const CENTRE = 120
const WIDTH = 18

const FILTERS = {
  fir: { label: 'linear-phase FIR (41 taps)', b: firLowpass(41, 0.5 * Math.PI, 'hamming'), a: [1] },
  butter: (() => {
    const f = iirLowpass('butter', 6, 0.35 * Math.PI)
    return { label: 'Butterworth, order 6', b: f.b, a: f.a }
  })(),
}
type Key = keyof typeof FILTERS
const FILTER_OPTIONS: { value: Key; label: string }[] = (Object.keys(FILTERS) as Key[]).map((k) => ({
  value: k,
  label: FILTERS[k].label,
}))
const INDEX = Array.from({ length: LENGTH }, (_, i) => i)

/**
 * A Gaussian tone burst through a filter. Its envelope is delayed by the group delay at the carrier frequency; the
 * carrier's phase is shifted by the phase delay.
 */
export function GroupDelayDemo() {
  const tk = useTokens()
  const { values, set } = useParams({ key: 'butter' as Key, carrier: 0.2 })
  const { b, a } = FILTERS[values.key]

  const r = useMemo(() => {
    const w0 = values.carrier * Math.PI
    const envelope = Array.from({ length: LENGTH }, (_, n) => Math.exp(-0.5 * ((n - CENTRE) / WIDTH) ** 2))
    const x = envelope.map((e, n) => e * Math.cos(w0 * n))
    const y = applyFilter(b, a, x)
    // Output envelope for the chart: the local maximum of |y| over one carrier period.
    const period = Math.max(2, Math.round((2 * Math.PI) / w0))
    const env = y.map((_, n) => {
      let m = 0
      for (let k = Math.max(0, n - (period >> 1)); k <= Math.min(LENGTH - 1, n + (period >> 1)); k++)
        m = Math.max(m, Math.abs(y[k]))
      return m
    })
    // Measured delay: shift of the energy centroid Σ n v[n]² / Σ v[n]² from input to output. The envelope's maximum
    // is a plateau a few samples wide, so its first index does not locate the delay.
    const centroid = (v: number[]) => {
      let num = 0
      let den = 0
      v.forEach((u, n) => {
        num += n * u * u
        den += u * u
      })
      return num / den
    }
    const tg = groupDelay(b, a, [w0])[0]
    // Phase delay needs the unwrapped phase at ω₀: evaluate the response on a grid from 0 to ω₀ and unwrap.
    const phases = toFlat(angle(responseAt(b, a, linspace(0, w0, 256)).h))
    const phase = toFlat(unwrap(phases))[phases.length - 1]
    return { x, y, env, tg, tp: -phase / w0, measured: centroid(y) - centroid(x) }
  }, [b, a, values.carrier])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'input burst', x: INDEX, y: r.x, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'output', x: INDEX, y: r.y, colour: tk.tab0 },
            { name: 'output envelope', x: INDEX, y: r.env, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'n', limits: [0, LENGTH - 1] }, y: { label: 'amplitude', limits: [-1.1, 1.1] } },
      ),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Group delay moves the envelope"
      caption="A Gaussian tone burst (grey) at carrier frequency $\omega_0$ passes through a filter. The envelope of the output (dashed) is delayed by the group delay $-d\varphi/d\omega$ at $\omega_0$; the carrier inside it is shifted by the phase delay $-\varphi/\omega_0$. For the linear-phase FIR filter the two are equal, 20 samples at every frequency. For the Butterworth filter the group delay depends on $\omega_0$ and grows sharply near its cutoff at $0.35\pi$, so different frequencies arrive at different times."
      controls={
        <>
          <Select label="filter" value={values.key} options={FILTER_OPTIONS} onChange={(v) => set({ key: v })} />
          <NumberField
            label="carrier ω₀ (×π)"
            value={values.carrier}
            onChange={(v) => set({ carrier: v })}
            min={0.05}
            max={0.45}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'group delay at ω₀', value: `${formatNumber(r.tg)} samples` },
        { label: 'phase delay at ω₀', value: `${formatNumber(r.tp)} samples` },
        { label: 'measured envelope delay', value: `${formatNumber(r.measured, { digits: 3 })} samples` },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
