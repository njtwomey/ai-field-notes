import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { audio } from 'omai-engine/signal'
import { toFlat } from 'omai-engine/tensor'

// The scales over an array of frequencies (Hz): HTK mel, Zwicker and Terhardt's Bark, the ERB number and the ERB.
const mel = (f: number[]) => toFlat(audio.hzToMel(f, true))
const bark = (f: number[]) => toFlat(audio.hzToBark(f, 'zwicker'))
const erbNumber = (f: number[]) => toFlat(audio.hzToErb(f))
const erbWidth = (f: number[]) => toFlat(audio.erbBandwidth(f))
const at = (scale: (f: number[]) => number[], f: number) => scale([f])[0]

type View = 'scales' | 'bandwidth'
const VIEWS: { value: View; label: string }[] = [
  { value: 'scales', label: 'scales' },
  { value: 'bandwidth', label: 'bandwidths' },
]

/** An axis range that grows with the data and never shrinks (restarting when `key` changes). */
function useHeld(values: readonly number[], key = ''): Range {
  const fit = niceRange(padRange(extentOf(values) ?? [0, 1], 0.04))
  const [held, setHeld] = useState({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** Mel, Bark and ERB-number scales against frequency, each normalised to its value at the top frequency. */
export function ScaleComparison() {
  const tk = useTokens()
  const { values, set } = useParams({ view: 'scales' as View, fMax: 8000, probe: 1000 })

  const r = useMemo(() => {
    const f = Array.from({ length: 400 }, (_, i) => 20 + ((values.fMax - 20) * i) / 399)
    const norm = (g: (x: number[]) => number[]) => {
      const top = at(g, values.fMax)
      return g(f).map((v) => v / top)
    }
    const critical = f.map((x) => 25 + 75 * (1 + 1.4 * (x / 1000) ** 2) ** 0.69)
    return { f, mel: norm(mel), bark: norm(bark), erb: norm(erbNumber), width: erbWidth(f), critical }
  }, [values.fMax])

  const scales = values.view === 'scales'
  const yRange = useHeld(scales ? [...r.mel, ...r.bark, ...r.erb, 0, 1] : [...r.width, ...r.critical], values.view)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        scales
          ? [
              lines([
                { name: 'mel', x: r.f, y: r.mel, colour: tk.tab0 },
                { name: 'Bark', x: r.f, y: r.bark, colour: tk.tab1 },
                { name: 'ERB number', x: r.f, y: r.erb, colour: tk.tab2 },
                {
                  name: 'linear',
                  x: [0, values.fMax],
                  y: [0, 1],
                  colour: tk.muted,
                  dash: 'dashed',
                  width: 1,
                  opacity: 0.7,
                },
              ]),
            ]
          : [
              lines([
                { name: 'ERB bandwidth (Hz)', x: r.f, y: r.width, colour: tk.tab2 },
                { name: 'critical bandwidth, Zwicker (Hz)', x: r.f, y: r.critical, colour: tk.tab1 },
              ]),
            ],
        {
          figure: fig,
          x: { label: 'frequency (Hz)', limits: [0, values.fMax] },
          y: { label: scales ? 'normalised scale value' : 'bandwidth (Hz)', limits: yRange },
        },
      ),
    [r, scales, values.fMax, yRange, tk],
  )

  const x = values.probe
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Auditory frequency scales"
      caption="Scales: mel, Bark and ERB number against frequency, each divided by its value at the top of the range so their shapes can be compared. All three are roughly linear at low frequencies and logarithmic above about 1 kHz: equal steps on them are closer to equal perceptual steps than equal steps in Hz. Bandwidths: the equivalent rectangular bandwidth and Zwicker's critical bandwidth, the width of the ear's frequency channels, which grow with frequency."
      controls={
        <>
          <Choice label="show" value={values.view} options={VIEWS} onChange={(v) => set({ view: v })} />
          <NumberField
            label="top frequency (Hz)"
            value={values.fMax}
            onChange={(v) => set({ fMax: v })}
            min={1000}
            max={20000}
            step={500}
            integer
          />
          <NumberField
            label="frequency to evaluate (Hz)"
            value={values.probe}
            onChange={(v) => set({ probe: v })}
            min={20}
            max={20000}
            step={10}
            integer
          />
        </>
      }
      readouts={[
        { label: 'mel', value: formatNumber(at(mel, x)) },
        { label: 'Bark', value: formatNumber(at(bark, x)) },
        { label: 'ERB number', value: formatNumber(at(erbNumber, x)) },
        { label: 'ERB (Hz)', value: formatNumber(at(erbWidth, x)) },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
