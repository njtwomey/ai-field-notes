import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { applyFilter, iirLowpass } from '../_shared/design'
import { Generator } from 'omai-engine/random'
import { filtfilt } from 'omai-engine/signal'
import { item, toFlat } from 'omai-engine/tensor'

const N = 300
const INDEX = Array.from({ length: N }, (_, i) => i)

/**
 * Forward–backward filtering (scipy.signal.filtfilt): filter, reverse, filter again, reverse. Odd reflection padding
 * at both ends and the filter's steady-state initial condition suppress the start-up transients.
 */
const zeroPhase = (b: number[], a: number[], x: number[]): number[] => toFlat(filtfilt(b, a, x))

/** A step and a pulse in noise, filtered causally and forward–backward with the same Butterworth filter. */
export function ZeroPhaseDemo() {
  const tk = useTokens()
  const { values, set } = useParams({ order: 4, cutoff: 0.08 })

  const r = useMemo(() => {
    const g = new Generator(5)
    const clean = Array.from({ length: N }, (_, n) => (n >= 80 ? 1 : 0) + Math.exp(-0.5 * ((n - 200) / 6) ** 2))
    const x = clean.map((v) => v + 0.15 * item(g.normal([])))
    const f = iirLowpass('butter', values.order, values.cutoff * Math.PI)
    const causal = applyFilter(f.b, f.a, x)
    const zero = zeroPhase(f.b, f.a, x)
    // Where each output crosses half the step height: the causal filter's crossing is delayed.
    const cross = (y: number[]) => y.findIndex((v, n) => n > 60 && v > 0.5)
    return { x, clean, causal, zero, delay: cross(causal) - cross(zero) }
  }, [values.order, values.cutoff])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'noisy input', x: INDEX, y: r.x, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: 'causal (filter once)', x: INDEX, y: r.causal, colour: tk.tab2 },
            { name: 'zero-phase (forward–backward)', x: INDEX, y: r.zero, colour: tk.tab0 },
            { name: 'clean signal', x: INDEX, y: r.clean, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'n', limits: [0, N - 1] }, y: { label: 'amplitude', limits: [-0.5, 2] } },
      ),
    [r, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Forward–backward filtering removes the delay"
      caption="A step at $n = 80$ and a pulse at $n = 200$ in noise. Filtering once with a Butterworth low-pass filter smooths the noise but delays and distorts the edges, because the filter's phase is not linear. Filtering forward, then backward in time, cancels the phase: the edges stay where they were and the pulse stays symmetric. The price is a squared magnitude response and a non-causal filter, usable only on recorded data."
      controls={
        <>
          <NumberField
            label="Butterworth order"
            value={values.order}
            onChange={(v) => set({ order: v })}
            min={1}
            max={8}
            step={1}
            integer
            format={(v) => String(v)}
          />
          <NumberField
            label="cutoff (×π)"
            value={values.cutoff}
            onChange={(v) => set({ cutoff: v })}
            min={0.02}
            max={0.4}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'step delay, causal vs zero-phase', value: `${r.delay} samples` },
        { label: 'effective order', value: `${2 * values.order} (magnitude squared)` },
        { label: 'gain at cutoff, zero-phase', value: `${formatNumber(-6.02)} dB` },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
