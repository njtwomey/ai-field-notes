/**
 * The monthly airline passenger series (Box and Jenkins), prepared for the neural forecasting figures: monthly log
 * changes standardised on the training months, the train and test split, the conversion of a forecast change back to
 * passengers, and two naive baselines. Every forecast is one step ahead from the true past.
 */
import { airPassengers } from 'omai-engine/datasets'
import { rootMeanSquaredError } from 'omai-engine/metrics'
import { toFlat } from 'omai-engine/tensor'
import { difference } from 'omai-engine/timeseries'

/** The last 24 months (1959 and 1960) are held out. */
export const TEST_MONTHS = 24

/** The series and its transforms. Month m is index m of `passengers` (January 1949 is 0, December 1960 is 143). */
export interface AirlineSeries {
  /** Decimal years, 144 values. */
  readonly times: number[]
  /** Passengers in thousands, 144 values. */
  readonly passengers: number[]
  /** Natural log of passengers, 144 values. */
  readonly logs: number[]
  /** Standardised log changes: change i is (log v[i+1] - log v[i] - mean) / sd, 143 values. */
  readonly changes: number[]
  /** Mean and standard deviation of the log changes over the training months. */
  readonly mean: number
  readonly sd: number
  /** The months whose forecasts are scored: the last `TEST_MONTHS`. */
  readonly testMonths: number[]
  /** Training uses the changes up to and including this index. */
  readonly lastTrainChange: number
}

/** Loads and transforms the series. */
export function airlineSeries(): AirlineSeries {
  const data = airPassengers()
  const times = toFlat(data.times)
  const passengers = toFlat(data.values)
  const logs = passengers.map(Math.log)
  const z = difference(logs)
  const nTrain = z.length - TEST_MONTHS
  const train = z.slice(0, nTrain)
  const mean = train.reduce((a, b) => a + b, 0) / nTrain
  const sd = Math.sqrt(train.reduce((a, b) => a + (b - mean) ** 2, 0) / nTrain)
  return {
    times,
    passengers,
    logs,
    changes: z.map((v) => (v - mean) / sd),
    mean,
    sd,
    testMonths: Array.from({ length: TEST_MONTHS }, (_, j) => passengers.length - TEST_MONTHS + j),
    lastTrainChange: nTrain - 1,
  }
}

/** The forecast of month m in passengers from a forecast of its standardised change over month m - 1. */
export const passengersFromChange = (s: AirlineSeries, month: number, change: number) =>
  Math.exp(s.logs[month - 1] + change * s.sd + s.mean)

/** Repeat last month: the forecast of month m is v[m - 1]. */
export const lastMonthForecast = (s: AirlineSeries, month: number) => s.passengers[month - 1]

/** Repeat last year's change: the forecast of month m is v[m - 1] v[m - 12] / v[m - 13]. */
export const seasonalChangeForecast = (s: AirlineSeries, month: number) =>
  (s.passengers[month - 1] * s.passengers[month - 12]) / s.passengers[month - 13]

/** Root mean squared error of forecasts over some months (the test months by default), in thousands of passengers. */
export function forecastRmse(
  s: AirlineSeries,
  forecast: (month: number) => number,
  months: readonly number[] = s.testMonths,
): number {
  return rootMeanSquaredError(
    months.map((m) => s.passengers[m]),
    months.map(forecast),
  ).estimate.value
}
