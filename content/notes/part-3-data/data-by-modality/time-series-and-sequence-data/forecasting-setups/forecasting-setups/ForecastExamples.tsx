import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { generate } from 'omai-engine/data'
import { seasonalSeries } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

const T = 120
/** Each panel is about 200 px high at the page width (720 px), and about 350 px wide on a narrow screen. */
const WIDE = 720 / 200
const NARROW = 350 / 200

type Seg = { from: [number, number]; to: [number, number] }

/** Segments as one curve, broken (NaN) between segments. */
const segmentCurve = (segs: Seg[]) => ({
  x: segs.flatMap((s) => [s.from[0], s.to[0], NaN]),
  y: segs.flatMap((s) => [s.from[1], s.to[1], NaN]),
})

/** How one series becomes many training examples: a look-back window as input and the next H values as target. */
export function ForecastExamples() {
  const { values, set } = useParams({ lookback: 24, horizon: 6, stride: 3, origin: 70 })
  const { lookback, horizon, stride, origin } = values
  const series = useMemo(() => {
    const y = toFlat(
      generate(seasonalSeries, {
        knobs: { n: T, period: 12, harmonics: 1, amplitude: 1.5, trend: 0.03, noise: 0.4, phi: 0 },
        key: keyFromPath(0, 'forecast-examples'),
      }).data.values,
    )
    return { t: y.map((_, i) => i), y }
  }, [])
  const view = useMemo(() => {
    const o = Math.max(lookback, Math.min(T - horizon, origin))
    const mask = (from: number, to: number) => series.y.map((v, i) => (i >= from && i < to ? v : NaN))
    const inputs: Seg[] = []
    const targets: Seg[] = []
    let count = 0
    // Origin o: input y[o - L .. o - 1], target y[o .. o + H - 1].
    for (let start = lookback; start + horizon <= T; start += stride) {
      const row = count + 1
      inputs.push({ from: [start - lookback, row], to: [start - 1, row] })
      targets.push({ from: [start, row], to: [start + horizon - 1, row] })
      count++
    }
    return { o, input: mask(o - lookback, o), target: mask(o, o + horizon), inputs, targets, count }
  }, [series, lookback, horizon, stride, origin])
  const t = useTokens()
  const buildOne = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'series', x: series.t, y: series.y, colour: t.muted, width: 1, opacity: 0.7 },
            { name: 'look-back input', x: series.t, y: view.input, colour: t.tab0, width: 3 },
            { name: 'horizon target', x: series.t, y: view.target, colour: t.tab1, width: 3 },
          ]),
        ],
        { figure: fig, title: 'one example', x: { label: 'time t', limits: [0, T] }, y: { label: 'y' } },
      ),
    [series, view, t],
  )
  const buildAll = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(view.inputs.length > 0
              ? [{ name: 'inputs', ...segmentCurve(view.inputs), colour: t.tab0, width: 2 }]
              : []),
            ...(view.targets.length > 0
              ? [{ name: 'targets', ...segmentCurve(view.targets), colour: t.tab1, width: 2 }]
              : []),
          ]),
        ],
        { figure: fig, title: 'all examples', x: { label: 'time t', limits: [0, T] }, y: { label: 'example' } },
      ),
    [view, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="From one series to training examples"
      caption={`Top: a monthly series of ${T} values. At the forecast origin, the input is the look-back window of the last L values and the target is the next H values. Drag the origin to move the example. Bottom: every example the series yields when the origin moves in steps of the stride, one row per example, the first at the bottom; inputs in one colour, targets in the other. Neighbouring examples overlap whenever the stride is shorter than L + H, and a target value of one example is an input value of a later one, so examples must be split by time, not at random.`}
      controls={
        <>
          <NumberField
            label="look-back L"
            value={lookback}
            onChange={(v) => set({ lookback: v })}
            min={1}
            max={60}
            integer
            ladder={[12, 24, 48]}
            slider={false}
          />
          <NumberField
            label="horizon H"
            value={horizon}
            onChange={(v) => set({ horizon: v })}
            min={1}
            max={24}
            integer
            ladder={[1, 6, 12]}
            slider={false}
          />
          <NumberField
            label="stride between origins"
            value={stride}
            onChange={(v) => set({ stride: v })}
            min={1}
            max={24}
            integer
            ladder={[1, 3, 12]}
            slider={false}
          />
          <NumberField
            label="forecast origin"
            value={origin}
            onChange={(v) => set({ origin: v })}
            min={1}
            max={T - 1}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'examples', value: String(view.count) },
        { label: 'values per example', value: `${lookback} in, ${horizon} out` },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={WIDE}
          narrowAspect={NARROW}
          build={buildOne}
          overlay={
            <DraggableLine
              axis="x"
              value={view.o}
              onChange={(x) => set({ origin: Math.max(1, Math.min(T - 1, Math.round(x))) })}
              min={1}
              max={T - 1}
              step={1}
              label="origin"
            />
          }
        />
        <ResponsiveChart aspect={WIDE} narrowAspect={NARROW} build={buildAll} />
      </div>
    </FigureFrame>
  )
}
