import { useCallback, useMemo, useState } from 'react'
import { permutationInvariant, scaleInvariantSdr } from 'omai-engine/metrics'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import { extentOf, niceRange, padRange, unionRange, type Figure, type Range } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useColourMode,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'

const N = 300
const T = Array.from({ length: N }, (_, n) => n)
// Two sources of different character: a smooth tone and a buzzy sawtooth.
const SOURCES = [T.map((n) => Math.sin((2 * Math.PI * 4 * n) / N)), T.map((n) => 2 * (((9 * n) / N) % 1) - 1)]
const NOISE = (() => {
  const g = new Generator(5)
  return [T.map(() => item(g.normal([]))), T.map(() => item(g.normal([])))]
})()

const siSdr = (ref: ArrayLike<number>, est: ArrayLike<number>) =>
  scaleInvariantSdr(Array.from(ref), Array.from(est)).estimate.value

/** A range that only grows while the figure is open (aifn `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}
const fitOf = (values: readonly number[]): Range => niceRange(padRange(extentOf(values) ?? [-1, 1], 0.05))

/**
 * A separator's outputs are unordered: it may return the tone on channel 2 and the sawtooth on channel 1. Scoring in
 * a fixed order then measures the labelling, not the separation; PIT scores the best assignment of outputs to sources.
 */
export function OutputOrder() {
  const tk = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ swapped: true as boolean, leak: 0.15, noise: 0.05 })
  const { swapped, leak, noise } = values

  const r = useMemo(() => {
    const order = swapped ? [1, 0] : [0, 1]
    // Output k contains mostly source order[k], some of the other source, and noise.
    const outputs = order.map((j, k) =>
      T.map((n) => (1 - leak) * SOURCES[j][n] + leak * SOURCES[1 - j][n] + noise * NOISE[k][n]),
    )
    // m[k][j]: SI-SDR of output k against source j.
    const m = outputs.map((o) => SOURCES.map((s) => siSdr(s, o)))
    const fixed = (m[0][0] + m[1][1]) / 2
    // permutation[j] is the output assigned to source j; with two sources it is its own inverse.
    const pit = permutationInvariant(SOURCES, outputs, siSdr)
    return { outputs, m, fixed, pit: pit.value, best: pit.permutation }
  }, [leak, noise, swapped])

  const yRange = useHeldRange(fitOf([...r.outputs[0], ...r.outputs[1]]))

  const buildWaves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'output 1', x: T, y: r.outputs[0], colour: tk.tab0, width: 2 },
            { name: 'output 2', x: T, y: r.outputs[1], colour: tk.tab1, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'sample', limits: [0, N - 1] }, y: { label: 'amplitude', limits: yRange } },
      ),
    [r, yRange, tk],
  )

  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(r.m, {
            x: [0, 1],
            y: [0, 1],
            smooth: 'cells',
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
            centre: 0,
            range: [-30, 30],
            label: 'SI-SDR (dB)',
            cellText: (v) => `${formatNumber(v)} dB`,
          }),
          points([{ name: 'assignment chosen by PIT', x: [...r.best], y: [0, 1], colour: tk.fg, size: 10 }]),
        ],
        {
          figure: fig,
          x: { label: 'source (0 = tone, 1 = sawtooth)', ticks: { interval: 1 } },
          y: { label: 'output (0, 1)', ticks: { interval: 1 } },
        },
      ),
    [r, mode, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which output is which source?"
      caption="A separator returns two outputs, each mostly one source with some leakage from the other and some noise. The heatmap is the SI-SDR of every output against every source. Scoring output 1 against source 1 and output 2 against source 2 gives a large negative number when the separator happened to return the sources in the other order, although the separation is good. PIT takes the better of the two assignments. Turn the swap off to see the fixed-order and PIT scores agree."
      controls={
        <>
          <Toggle label="outputs in swapped order" value={swapped} onChange={(v) => set({ swapped: v })} />
          <NumberField
            label="leakage from the other source"
            value={leak}
            onChange={(v) => set({ leak: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="noise level"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.01}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'fixed-order mean SI-SDR (dB)', value: formatNumber(r.fixed) },
        { label: 'PIT mean SI-SDR (dB)', value: formatNumber(r.pit) },
        { label: 'assignment', value: r.best[0] === 0 ? 'output 1 → source 1' : 'output 1 → source 2' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 260} narrowAspect={350 / 260} build={buildWaves} />
        <ResponsiveChart className="min-w-0" aspect={720 / 260} narrowAspect={350 / 260} build={buildMatrix} />
      </div>
    </FigureFrame>
  )
}
