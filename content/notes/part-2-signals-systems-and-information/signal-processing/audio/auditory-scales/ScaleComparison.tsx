import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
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
  const probe = Math.min(values.probe, values.fMax)
  // The curves' values at the evaluated frequency, marked on the chart.
  const marks = useMemo(() => {
    const top = (g: (x: number[]) => number[]) => at(g, values.fMax)
    return scales
      ? [
          { y: at(mel, probe) / top(mel), colour: tk.tab0 },
          { y: at(bark, probe) / top(bark), colour: tk.tab1 },
          { y: at(erbNumber, probe) / top(erbNumber), colour: tk.tab2 },
        ]
      : [
          { y: at(erbWidth, probe), colour: tk.tab2 },
          { y: 25 + 75 * (1 + 1.4 * (probe / 1000) ** 2) ** 0.69, colour: tk.tab1 },
        ]
  }, [scales, probe, values.fMax, tk])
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
              ...marks.map((m) => points([{ x: [probe], y: [m.y], colour: m.colour, size: 6 }])),
            ]
          : [
              lines([
                { name: 'ERB bandwidth (Hz)', x: r.f, y: r.width, colour: tk.tab2 },
                { name: 'critical bandwidth, Zwicker (Hz)', x: r.f, y: r.critical, colour: tk.tab1 },
              ]),
              ...marks.map((m) => points([{ x: [probe], y: [m.y], colour: m.colour, size: 6 }])),
            ],
        {
          figure: fig,
          x: { label: 'frequency (Hz)', limits: [0, values.fMax] },
          y: { label: scales ? 'normalised scale value' : 'bandwidth (Hz)', limits: yRange },
        },
      ),
    [r, scales, values.fMax, yRange, tk, marks, probe],
  )

  const x = probe
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Auditory frequency scales"
      caption="Scales: mel, Bark and ERB number against frequency, each divided by its value at the top of the range so their shapes can be compared. All three are roughly linear at low frequencies and logarithmic above about 1 kHz: equal steps on them are closer to equal perceptual steps than equal steps in Hz. Bandwidths: the equivalent rectangular bandwidth and Zwicker's critical bandwidth, the width of the ear's frequency channels, which grow with frequency. Drag the vertical line, or use its field, to choose the frequency the readouts evaluate; dots mark each curve there."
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
            max={values.fMax}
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
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab3}
            axis="x"
            value={probe}
            onChange={(v) => set({ probe: Math.min(values.fMax, Math.max(20, Math.round(v / 10) * 10)) })}
            min={20}
            max={values.fMax}
            step={10}
            label="frequency to evaluate"
          />
        }
      />
    </FigureFrame>
  )
}
