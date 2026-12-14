import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { medianFilter, uniformFilter1d } from 'omai-engine/signal/image'
import { item, toFlat } from 'omai-engine/tensor'

const N = 250
const INDEX = Array.from({ length: N }, (_, i) => i)

/** Running median and running mean over a centred window of 2m + 1 samples, repeating the end samples at the edges. */
const runningMedian = (x: number[], m: number) => toFlat(medianFilter(x, 2 * m + 1, { mode: 'nearest' }))
const runningMean = (x: number[], m: number) => toFlat(uniformFilter1d(x, 2 * m + 1, -1, { mode: 'nearest' }))

/** Samples needed to rise from 10 % to 90 % of the step at n = 120 (step height 1, from 0 to 1). */
function riseWidth(y: number[]): number {
  const lo = y.findIndex((v, n) => n > 90 && v > 0.1)
  const hi = y.findIndex((v, n) => n > 90 && v > 0.9)
  return lo < 0 || hi < 0 ? NaN : hi - lo
}

/** A step and a ramp with small Gaussian noise and sparse impulses, smoothed by a running median and a running mean. */
export function MedianVsMean() {
  const tk = useTokens()
  const { values, set } = useParams({ half: 3, rate: 0.08 })

  const r = useMemo(() => {
    const g = new Generator(11)
    const clean = Array.from({ length: N }, (_, n) => (n < 120 ? 0 : n < 180 ? 1 : 1 - (n - 180) / 70))
    const x = clean.map((v) => {
      const u = item(g.uniform([]))
      const impulse = u < values.rate ? (item(g.uniform([])) < 0.5 ? -2.5 : 2.5) : 0
      return v + 0.05 * item(g.normal([])) + impulse
    })
    const med = runningMedian(x, values.half)
    const avg = runningMean(x, values.half)
    const rms = (y: number[]) => Math.sqrt(y.reduce((s, v, n) => s + (v - clean[n]) ** 2, 0) / N)
    return { x, clean, med, avg, rmsMed: rms(med), rmsAvg: rms(avg), riseMed: riseWidth(med), riseAvg: riseWidth(avg) }
  }, [values.half, values.rate])

  const L = 2 * values.half + 1
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'input with impulses', x: INDEX, y: r.x, colour: tk.muted, width: 1, opacity: 0.7 },
            { name: `moving average (${L} points)`, x: INDEX, y: r.avg, colour: tk.tab2 },
            { name: `median (${L} points)`, x: INDEX, y: r.med, colour: tk.tab0 },
            { name: 'clean signal', x: INDEX, y: r.clean, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'n', limits: [0, N - 1] }, y: { label: 'amplitude', limits: [-3, 3.5] } },
      ),
    [r, L, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Running median against running mean"
      caption="A step at $n = 120$ followed by a ramp, with small Gaussian noise and random impulses of $\pm 2.5$. The moving average spreads every impulse over its window and blurs the step. The median ignores an impulse as long as fewer than half the samples in the window are outliers, and passes the step unchanged. Raise the impulse rate until clusters of more than $m$ impulses appear in one window: the median then fails too."
      controls={
        <>
          <NumberField
            label="half-width m (window 2m + 1)"
            value={values.half}
            onChange={(v) => set({ half: v })}
            min={1}
            max={12}
            step={1}
            integer
            format={(v) => `${v}  (${2 * v + 1} points)`}
          />
          <NumberField
            label="impulse probability per sample"
            value={values.rate}
            onChange={(v) => set({ rate: v })}
            min={0}
            max={0.3}
            step={0.01}
            format={(v) => v.toFixed(2)}
          />
        </>
      }
      readouts={[
        { label: 'RMS error, median', value: formatNumber(r.rmsMed) },
        { label: 'RMS error, moving average', value: formatNumber(r.rmsAvg) },
        { label: '10–90 % rise of step, median / average', value: `${r.riseMed} / ${r.riseAvg} samples` },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
