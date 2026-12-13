import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { centreCurve, sampleTimes } from './winding'

/** Seconds of signal. */
const DURATION = 4
const STEP = 0.01
const F_MAX = 6
const M = Math.round(F_MAX / STEP) + 1
const TIMES = sampleTimes(DURATION)

const tone = (f: number, a: number) => TIMES.map((s) => a * Math.cos(2 * Math.PI * f * s))
const snap = (v: number) => Math.round(v * 10) / 10

/**
 * Linearity of the winding machine: two cosines, their sum, and the real part of the centre of mass of each. The sum's
 * curve equals the sum of the two tones' curves at every winding frequency.
 */
export function SumOfTones() {
  const t = useTokens()
  const { values, set } = useParams({ f1: 2, a1: 1, f2: 3, a2: 1 })
  const { f1, a1, f2, a2 } = values

  const r = useMemo(() => {
    const g1 = tone(f1, a1)
    const g2 = tone(f2, a2)
    const sum = g1.map((v, i) => v + g2[i])
    const c1 = centreCurve(g1, STEP, M)
    const c2 = centreCurve(g2, STEP, M)
    const cs = centreCurve(sum, STEP, M)
    const gap = Math.max(...cs.re.map((v, k) => Math.abs(v - c1.re[k] - c2.re[k])))
    const at = (f: number) => cs.re[Math.round(f / STEP)]
    return { g1, g2, sum, f: cs.f, c1: c1.re, c2: c2.re, cs: cs.re, gap, at1: at(f1), at2: at(f2) }
  }, [f1, a1, f2, a2])

  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'tone 1', x: TIMES, y: r.g1, colour: t.tab0, width: 1 },
            { name: 'tone 2', x: TIMES, y: r.g2, colour: t.tab1, width: 1 },
            { name: 'sum', x: TIMES, y: r.sum, colour: t.fg, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time $t$ (s)', limits: [0, DURATION] },
          y: { label: '$g(t)$', limits: [-4.2, 4.2] },
        },
      ),
    [r, t],
  )

  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'tone 1', x: r.f, y: r.c1, colour: t.tab0, width: 1.5 },
            { name: 'tone 2', x: r.f, y: r.c2, colour: t.tab1, width: 1.5 },
            { name: 'sum', x: r.f, y: r.cs, colour: t.fg, width: 2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'winding frequency $f$ (Hz)', limits: [0, F_MAX] },
          y: { label: 'real part of the centre of mass', limits: [-0.6, 2.1] },
        },
      ),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sum in, spikes out"
      caption="Top: two cosines of 4 s and their sum, the only signal a microphone would record. Bottom: the real part of the centre of mass of each, against the winding frequency $f$. The dashed ink curve, for the sum, is the sum of the two coloured curves at every $f$, so the mixture shows a spike at each tone's frequency, of height half its amplitude. Drag the coloured vertical lines to move the tones, or set frequencies and amplitudes in the fields. It opens on 2 Hz and 3 Hz at amplitude 1: the sum's curve reaches 0.50 at both. Tones 0.1 Hz apart give a single peak, of height 0.76: telling closer tones apart needs a longer recording."
      controls={
        <>
          <NumberField
            label="tone 1 frequency (Hz)"
            value={f1}
            onChange={(v) => set({ f1: v })}
            min={0.5}
            max={5.5}
            step={0.1}
          />
          <NumberField
            label="tone 1 amplitude"
            value={a1}
            onChange={(v) => set({ a1: v })}
            min={0}
            max={2}
            step={0.1}
          />
          <NumberField
            label="tone 2 frequency (Hz)"
            value={f2}
            onChange={(v) => set({ f2: v })}
            min={0.5}
            max={5.5}
            step={0.1}
          />
          <NumberField
            label="tone 2 amplitude"
            value={a2}
            onChange={(v) => set({ a2: v })}
            min={0}
            max={2}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'sum at $f_1$', value: formatNumber(r.at1) },
        { label: 'sum at $f_2$', value: formatNumber(r.at2) },
        { label: 'largest gap between the sum and tone 1 + tone 2', value: r.gap.toExponential(1) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={buildTime} />
        <ResponsiveChart
          aspect={720 / 280}
          narrowAspect={1.4}
          build={buildSpectrum}
          overlay={
            <>
              <DraggableLine
                axis="x"
                value={f1}
                onChange={(v) => set({ f1: snap(v) })}
                min={0.5}
                max={5.5}
                step={0.1}
                label="tone 1"
                colour={t.tab0}
              />
              <DraggableLine
                axis="x"
                value={f2}
                onChange={(v) => set({ f2: snap(v) })}
                min={0.5}
                max={5.5}
                step={0.1}
                label="tone 2"
                colour={t.tab1}
              />
            </>
          }
        />
      </div>
    </FigureFrame>
  )
}
