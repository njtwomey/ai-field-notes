/**
 * A temporal convolutional network (omai's `blocks.TCN`, Bai, Kolter and Koltun 2018) with a 1x1 convolution head,
 * trained by full-batch Adam to forecast the next standardised log change of the airline series at every month at once;
 * run in the site's stage worker.
 */
import { mse } from 'omai-engine/losses'
import { blocks, Conv1d, fit, parameterCounts, Sequential } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { slice, tensor, toFlat } from 'omai-engine/tensor'
import { xy } from 'omai-engine/data'
import { airlineSeries, passengersFromChange } from '../_shared/airline'

/** The network and its training run. */
export interface TcnForecastInput {
  /** Kernel size k. */
  readonly kernel: number
  /** Residual blocks n, with dilations 1, 2, ..., 2^(n-1). */
  readonly blocks: number
  /** Channels per block. */
  readonly channels: number
  readonly epochs: number
  readonly learningRate: number
  readonly seed: number
}

/** The trained network's one-step forecasts and its size. */
export interface TcnForecastResult {
  readonly input: TcnForecastInput
  /** Forecast of every month in passengers (thousands); months 0 and 1 have none (NaN). */
  readonly forecasts: number[]
  readonly receptiveField: number
  readonly parameters: number
  /** Training loss (mean squared error of standardised changes) per step. */
  readonly losses: number[]
}

/**
 * Output i of the network reads the changes 0..i and forecasts change i + 1, the change into month i + 2. Training
 * scores the outputs whose targets lie in the training months; causality keeps the test months unseen.
 */
export function trainTcnForecaster(input: TcnForecastInput, progress: (fraction: number) => void): TcnForecastResult {
  const s = airlineSeries()
  const T = s.changes.length
  const x = tensor([[s.changes.slice(0, T - 1)]])
  const nTrain = s.lastTrainChange
  const target = tensor([[s.changes.slice(1, nTrain + 1)]])
  const tcn = new blocks.TCN(
    1,
    Array.from({ length: input.blocks }, () => input.channels),
    {
      kernelSize: input.kernel,
      dropout: 0,
      key: keyFromPath(input.seed, 1),
    },
  )
  const net = new Sequential(tcn, new Conv1d(input.channels, 1, 1, { key: keyFromPath(input.seed, 2) }))
  let done = 0
  const run = fit(net, xy([[0]], [[0]]), {
    objective: (params, _batch, scope) => {
      done++
      if (done % 20 === 0) progress(Math.min(1, done / input.epochs))
      return mse(slice(scope.apply(params, x), [0, 0, 0], [1, 1, nTrain]), target)
    },
    optimizer: adam({ learningRate: input.learningRate }),
    epochs: input.epochs,
    key: keyFromPath(input.seed, 3),
  })
  const out = toFlat(net.forward(x))
  const forecasts = s.passengers.map((_, m) => (m < 2 ? Number.NaN : passengersFromChange(s, m, out[m - 2])))
  return {
    input,
    forecasts,
    receptiveField: tcn.receptiveField,
    parameters: parameterCounts(net).total,
    losses: [...run.losses],
  }
}
