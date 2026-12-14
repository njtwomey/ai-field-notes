import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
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
import { unwrap } from 'omai-engine/signal'
import { freqz as responseAt } from 'omai-engine/systems'
import { toFlat } from 'omai-engine/tensor'
import { applyFilter, db, iirLowpass, response as freqz } from '../_shared/design'

type Preset = 'smoother' | 'average' | 'recursive' | 'butter'

const PRESETS: Record<Preset, { label: string; b: number[]; a: number[] }> = {
  smoother: { label: '[¼, ½, ¼]', b: [0.25, 0.5, 0.25], a: [1] },
  average: { label: '5-point average', b: [0.2, 0.2, 0.2, 0.2, 0.2], a: [1] },
  recursive: { label: '$y = 0.8y[n-1] + 0.2x$', b: [0.2], a: [1, -0.8] },
  butter: (() => {
    const f = iirLowpass('butter', 4, 0.3 * Math.PI)
    return { label: 'Butterworth, order 4', b: f.b, a: f.a }
  })(),
}
const PRESET_OPTIONS: { value: Preset; label: string }[] = (Object.keys(PRESETS) as Preset[]).map((k) => ({
  value: k,
  label: PRESETS[k].label,
}))
const T0 = 200
const SHOW = 60

/** An axis range that grows with the data and never shrinks (restarting when `key` changes). */
function useHeld(values: readonly number[], key = ''): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * The frequency response of a filter, and what it does to one sinusoid: drag the test frequency on the magnitude plot
 * to see the output scaled by |H| and shifted by the phase ∠H.
 */
export function ResponseExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({ preset: 'butter' as Preset, w0: 0.2 })
  const { b, a } = PRESETS[values.preset]

  const response = useMemo(() => {
    const f = freqz(b, a, 512)
    return {
      x: f.omega.map((w) => w / Math.PI),
      mag: f.magnitude.map((m) => db(m, -80)),
      phase: toFlat(unwrap(f.phase)),
    }
  }, [b, a])

  const at = useMemo(() => {
    const omega = values.w0 * Math.PI
    // H(e^{iω₀}) = B(e^{iω₀}) / A(e^{iω₀}) at the one frequency ω₀.
    const h = responseAt(b, a, [omega]).h
    const re = toFlat(h.re)[0]
    const im = toFlat(h.im)[0]
    const input = Array.from({ length: T0 + SHOW }, (_, n) => Math.cos(omega * n))
    const output = applyFilter(b, a, input)
    const n = Array.from({ length: SHOW }, (_, i) => T0 + i)
    return {
      gain: Math.hypot(re, im),
      phase: Math.atan2(im, re),
      n,
      input: n.map((k) => input[k]),
      output: n.map((k) => output[k]),
    }
  }, [b, a, values.w0])

  const phaseRange = useHeld(response.phase)
  const snap = (v: number) => Number((Math.round(v / 0.01) * 0.01).toFixed(2))

  const magnitude = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '$|H|$ (dB)', x: response.x, y: response.mag, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: '$\\omega / \\pi$', limits: [0, 1] },
        y: { label: 'magnitude (dB)', limits: [-80, 5] },
      }),
    [response, tk],
  )
  const phase = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: '$\\angle H$ (unwrapped)', x: response.x, y: response.phase, colour: tk.tab0 }])], {
        figure: fig,
        x: { label: '$\\omega / \\pi$', limits: [0, 1] },
        y: { label: 'phase (rad)', limits: phaseRange },
      }),
    [response, phaseRange, tk],
  )
  const time = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'input $\\cos(\\omega_0 n)$', x: at.n, y: at.input, colour: tk.tab1, dash: 'dashed' },
            { name: 'output (steady state)', x: at.n, y: at.output, colour: tk.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$n$', limits: [T0, T0 + SHOW - 1] },
          y: { label: 'amplitude', limits: [-1.2, 1.2] },
        },
      ),
    [at, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What a frequency response means"
      caption="A sinusoid passes through a linear time-invariant filter as a sinusoid of the same frequency, scaled by $|H(e^{i\omega_0})|$ and shifted by $\angle H(e^{i\omega_0})$. Drag $\omega_0$ along the magnitude response and compare the input (dashed) with the output after the start-up transient has died away. The phase delay $-\angle H/\omega_0$ is the shift in samples."
      controls={
        <>
          <Select label="filter" value={values.preset} options={PRESET_OPTIONS} onChange={(v) => set({ preset: v })} />
          <NumberField
            label="test frequency $\omega_0$ ($\times\pi$)"
            value={values.w0}
            onChange={(v) => set({ w0: v })}
            min={0.01}
            max={0.99}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: '$|H(e^{i\\omega_0})|$', value: formatNumber(at.gain) },
        { label: 'gain (dB)', value: formatNumber(20 * Math.log10(at.gain)) },
        { label: '$\\angle H$ (rad)', value: formatNumber(at.phase) },
        { label: 'phase delay (samples)', value: formatNumber(-at.phase / (values.w0 * Math.PI)) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart
            className="min-w-0"
            aspect={720 / 240}
            narrowAspect={1.45}
            build={magnitude}
            overlay={
              <DraggableLine
                colour={tk.tab2}
                axis="x"
                value={values.w0}
                onChange={(v) => set({ w0: snap(v) })}
                min={0.01}
                max={0.99}
                step={0.01}
                label="$\omega_0$"
              />
            }
          />
          <ResponsiveChart className="min-w-0" aspect={720 / 240} narrowAspect={1.45} build={phase} />
        </div>
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={time} />
      </div>
    </FigureFrame>
  )
}
