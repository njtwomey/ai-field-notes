import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { airlineSeries, lastMonthForecast, seasonalChangeForecast, forecastRmse } from '../_shared/airline'
import type { TcnForecastInput, TcnForecastResult } from './tcn-forecast.stage'

const SERIES = airlineSeries()
const FIRST_TEST = SERIES.testMonths[0]
const LAST = SERIES.passengers.length - 1
const Y_LIMITS: [number, number] = [50, 700]
const LAST_MONTH_RMSE = forecastRmse(SERIES, (m) => lastMonthForecast(SERIES, m))
const SEASONAL_RMSE = forecastRmse(SERIES, (m) => seasonalChangeForecast(SERIES, m))
const SEASONAL_FORECASTS = SERIES.testMonths.map((m) => seasonalChangeForecast(SERIES, m))
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
const monthName = (m: number) => `${MONTHS[m % 12]} ${1949 + Math.floor(m / 12)}`
const monthOf = (year: number) => Math.min(LAST, Math.max(13, Math.round((year - 1949) * 12)))

/** Keeps the last finished result drawn while a new run trains. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * A temporal convolutional network trained in the browser on the monthly airline passenger series, forecasting each
 * month one step ahead from the true past, beside two naive forecasts. The shaded window is the history one forecast
 * reads; the forecast month can be dragged.
 */
export function TcnForecast() {
  const t = useTokens()
  const { values: p, set } = useParams({
    kernel: 2,
    blocks: 3,
    channels: 8,
    epochs: 300,
    learningRate: 0.01,
    seed: 1,
    month: 134,
  })
  const { kernel, blocks, channels, epochs, learningRate, seed, month } = p

  const stages = useMemo(
    () => [
      contentStage<undefined, TcnForecastResult>({
        name: 'training',
        module: 'temporal-convolutional-networks/tcn-forecast',
        fn: 'trainTcnForecaster',
        input: (): TcnForecastInput => ({ kernel, blocks, channels, epochs, learningRate, seed }),
      }),
    ],
    [kernel, blocks, channels, epochs, learningRate, seed],
  )
  const job = useJob<TcnForecastResult>({ stages, inputs: [kernel, blocks, channels, epochs, learningRate, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase !== 'done'

  // Receptive field from the network that was trained, or from the formula while the first run trains.
  const R = result?.receptiveField ?? 1 + 2 * (kernel - 1) * (2 ** blocks - 1)
  // The forecast of month m reads the changes into months m - R .. m - 1, so the levels of months m - R - 1 .. m - 1.
  const windowStart = Math.max(0, month - R - 1)
  const reachesLastYear = R >= 12

  const summary = useMemo(() => {
    if (!result) return null
    const tcnRmse = forecastRmse(SERIES, (m) => result.forecasts[m])
    // Training months: every month from March 1949 to December 1958 has a one-step forecast.
    const trained = SERIES.passengers.slice(2, FIRST_TEST).map((_, i) => i + 2)
    const trainRmse = forecastRmse(SERIES, (m) => result.forecasts[m], trained)
    return { tcnRmse, trainRmse }
  }, [result])

  const build = useCallback(
    (fig: Figure) => {
      const tm = SERIES.times
      const forecastMonths = result ? tm.slice(2).map((_, i) => i + 2) : []
      return cartesian(
        [
          band([
            {
              name: 'history read by the forecast',
              x: [tm[windowStart], tm[month - 1]],
              lower: [Y_LIMITS[0], Y_LIMITS[0]],
              upper: [Y_LIMITS[1], Y_LIMITS[1]],
              colour: t.tab2,
              opacity: 0.15,
            },
          ]),
          lines([
            {
              name: 'test months begin',
              x: [tm[FIRST_TEST] - 1 / 24, tm[FIRST_TEST] - 1 / 24],
              y: Y_LIMITS,
              colour: t.muted,
              dash: 'dashed',
              width: 1,
            },
            { name: 'passengers', x: tm, y: SERIES.passengers, colour: t.fg, width: 1.5 },
            {
              name: 'TCN forecast',
              x: forecastMonths.map((m) => tm[m]),
              y: forecastMonths.map((m) => result?.forecasts[m] ?? Number.NaN),
              colour: t.tab0,
              width: 1.5,
              opacity: stale ? 0.4 : 1,
            },
            {
              name: "repeat last year's change",
              x: SERIES.testMonths.map((m) => tm[m]),
              y: SEASONAL_FORECASTS,
              colour: t.tab1,
              dash: 'dashed',
              width: 1.5,
            },
          ]),
          points([
            {
              name: 'same month a year earlier',
              x: [tm[month - 12]],
              y: [SERIES.passengers[month - 12]],
              colour: t.tab1,
              size: 9,
            },
            ...(result
              ? [
                  {
                    name: 'TCN forecast of the chosen month',
                    x: [tm[month]],
                    y: [result.forecasts[month]],
                    colour: t.fg,
                    symbol: 'diamond' as const,
                    size: 11,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'year', limits: [1949, 1961] },
          y: { label: 'passengers (thousands)', limits: Y_LIMITS },
        },
      )
    },
    [result, stale, month, windowStart, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Does the receptive field reach last year?"
      caption={`Monthly international airline passengers, 1949 to 1960 (ink). A temporal convolutional network (blue) reads the standardised monthly changes of the log series and forecasts each month's change one step ahead from the true past; it is trained in your browser's worker by full-batch Adam on the months before 1959, and the grey dashed line marks the start of the 24 test months. The orange dashed line repeats last year's change: the forecast of a month is last month's value times the change from the same month a year earlier. Drag the vertical line to choose a forecast month: the green window is the history that forecast reads, and the orange dot is the same month a year earlier. With kernel 2 and seed 1, two blocks give a receptive field of 7 months: the window misses last year, and the network fits the training months closely (RMSE 5.2 thousand) but fails on the test months (58.6). Three blocks reach 15 months and the test RMSE drops to 23.3, against 19.7 for repeating last year's change.${job.phase === 'error' ? ' (Training failed.)' : ''}`}
      controls={
        <>
          <NumberField
            label="kernel size $k$"
            value={kernel}
            onChange={(v) => set({ kernel: v })}
            min={2}
            max={5}
            step={1}
            integer
            ladder={[2, 3]}
          />
          <NumberField
            label="residual blocks $n$"
            value={blocks}
            onChange={(v) => set({ blocks: v })}
            min={1}
            max={5}
            step={1}
            integer
            ladder={[2, 3, 4]}
          />
          <NumberField
            label="channels"
            value={channels}
            onChange={(v) => set({ channels: v })}
            min={2}
            max={16}
            step={1}
            integer
            ladder={[4, 8]}
          />
          <NumberField
            label="training steps (Adam)"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={10}
            max={2000}
            step={10}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="learning rate"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.1}
            log
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'receptive field R (months)', value: String(R) },
        { label: 'window reaches last year', value: reachesLastYear ? 'yes' : 'no' },
        { label: 'parameters', value: result ? String(result.parameters) : 'training…' },
        { label: 'forecast month', value: monthName(month) },
        { label: 'TCN train RMSE', value: summary ? formatNumber(summary.trainRmse) : 'training…' },
        { label: 'TCN test RMSE', value: summary ? formatNumber(summary.tcnRmse) : 'training…' },
        { label: "repeat last year's change, test RMSE", value: formatNumber(SEASONAL_RMSE) },
        { label: 'repeat last month, test RMSE', value: formatNumber(LAST_MONTH_RMSE) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={SERIES.times[month]}
            onChange={(v) => set({ month: monthOf(v) })}
            min={SERIES.times[13]}
            max={SERIES.times[LAST]}
            step={1 / 12}
            label="forecast month"
          />
        }
      />
    </FigureFrame>
  )
}
