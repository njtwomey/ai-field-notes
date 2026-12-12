import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { oneHotEncoder } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { rootMeanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { concat, slice, tensor, toFlat, type Value } from 'omai-engine/tensor'

const WEEKS = 20
const DAYS = 7 * WEEKS
/** The last four weeks are held out: the model is fitted on the past and scored on the future. */
const TRAIN = DAYS - 28
const days = Array.from({ length: DAYS }, (_, t) => t)

const ENCODINGS = [
  { value: 'none', label: 'elapsed days only' },
  { value: 'number', label: '+ weekday as a number 0–6' },
  { value: 'indicators', label: '+ weekday indicators' },
] as const
type Encoding = (typeof ENCODINGS)[number]['value']

/** The design matrix for each encoding: elapsed days, plus the weekday read off the day index. */
function design(encoding: Encoding): Value {
  const elapsed = tensor(days.map((t) => [t]))
  // Day 0 is a Monday; the weekday is the day index modulo 7.
  const weekday = days.map((t) => [t % 7])
  if (encoding === 'none') return elapsed
  if (encoding === 'number') return concat([elapsed, tensor(weekday)], 1)
  const indicators = oneHotEncoder({ drop: 'first' }).fit({ x: weekday }).transform(weekday)
  return concat([elapsed, indicators], 1)
}

/** A daily series with a trend and a weekly cycle, fitted by least squares with three encodings of the weekday. */
export function WeekdayFeatures() {
  const { values, set } = useParams({ encoding: 'indicators' as Encoding, second: 0.6, noise: 0.3, seed: 1 })
  const { encoding, second, noise, seed } = values
  // aifn's seasonalSeries, composed: a trend of 0.02 per day, two weekly harmonics of amplitudes 1 and `second`, and
  // white noise of sd `noise` drawn from one seeded normal vector.
  const y = useMemo(() => {
    const z = toFlat(new Generator(keyFromPath(0, `date-and-time-features/${seed}`)).normal([DAYS]))
    return days.map(
      (t, i) =>
        0.02 * t + Math.sin((2 * Math.PI * t) / 7) + second * Math.sin((4 * Math.PI * t) / 7) + noise * (z[i] ?? 0),
    )
  }, [second, noise, seed])
  const fits = useMemo(
    () =>
      Object.fromEntries(
        ENCODINGS.map(({ value }) => {
          const x = design(value)
          const model = linearModel().fit({ x: slice(x, [0], [TRAIN]), y: y.slice(0, TRAIN) })
          const fitted = toFlat(model.predict(x))
          const test = rootMeanSquaredError(y.slice(TRAIN), fitted.slice(TRAIN)).estimate.value
          return [value, { fitted, test }]
        }),
      ) as Record<Encoding, { fitted: number[]; test: number }>,
    [y],
  )
  const tk = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'training days', x: days.slice(0, TRAIN), y: y.slice(0, TRAIN), colour: tk.tab0 }]),
          points([{ name: 'held-out days', x: days.slice(TRAIN), y: y.slice(TRAIN), colour: tk.muted }]),
          lines([{ name: 'fitted and forecast', x: days, y: fits[encoding].fitted, colour: tk.fg, width: 2 }]),
        ],
        { figure: fig, x: { label: 'day (day 0 is a Monday)', limits: [0, DAYS - 1] }, y: { label: 'value' } },
      ),
    [y, fits, encoding, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Weekday features for a daily series"
      caption="A daily series with a linear trend and a weekly cycle made of two harmonics, so the weekly shape is not a single sine wave. Least squares is fitted on the first sixteen weeks (coloured points) and scored on the last four (grey points). With elapsed days only, the model fits the trend and misses the cycle. The weekday as one number 0 to 6 forces the weekly effect to be a straight line from Monday to Sunday. Six indicator columns, one per weekday after Monday, let each weekday have its own level and capture any weekly shape."
      controls={
        <>
          <Select label="features" value={encoding} options={ENCODINGS} onChange={(v) => set({ encoding: v })} />
          <NumberField
            label="second weekly harmonic"
            value={second}
            onChange={(v) => set({ second: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField label="noise sd" value={noise} onChange={(v) => set({ noise: v })} min={0} max={1} step={0.05} />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={ENCODINGS.map(({ value, label }) => ({
        label: `held-out RMSE, ${label}`,
        value: formatNumber(fits[value].test),
      }))}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
