/**
 * The training run of the mixture density network figure, in the stage worker: an MDN and the squared-error network of
 * the same body, each fitted by full-batch Adam (step 0.01, gradient norm clipped at 10) on standardised inputs, with
 * the parameters, the MDN's NLL and the squared-error network's MSE read at about 40 checkpoints.
 */

import { xy } from 'omai-engine/data'
import { mse } from 'omai-engine/losses'
import { fit } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { concat, item, reshape, tensor, toFlat, treeLeaves, type Value } from 'omai-engine/tensor'
import { bishopData, mixtureNll, network, standardisation, xavierParams } from './mdn'

/** The run's input. */
export type MdnRunInput = { noise: number; components: number; width: number; steps: number }

/** One checkpoint: both networks' flat parameters and their training losses. */
export type MdnCheckpoint = { step: number; mixture: number[]; mean: number[]; nll: number; mse: number }

/** The run: its input, the data and the input standardisation, and the checkpoints from step 0. */
export type MdnRun = {
  input: MdnRunInput
  data: { x: number[]; t: number[] }
  std: { shift: number; scale: number }
  checkpoints: MdnCheckpoint[]
}

const flatParams = (p: unknown): Value =>
  concat(
    treeLeaves(p).map((v) => reshape(v, [-1])),
    0,
  )

export function mdnRun(input: MdnRunInput, progress: (fraction: number) => void): MdnRun {
  const { noise, components, width, steps } = input
  const data = bishopData(noise)
  const std = standardisation(data.x)
  const train = xy(
    data.x.map((v) => [(v - std.shift) / std.scale]),
    data.t.map((v) => [v]),
  )
  const y = tensor(data.t)
  const every = Math.max(1, Math.round(steps / 40))
  const options = { optimizer: adam({ learningRate: 0.01 }), epochs: steps, clipNorm: 10 }
  const mixtureNet = xavierParams(network('mixture', components, width), keyFromPath(0, 'mdn', 'mixture'))
  const mixtureFit = fit(mixtureNet, train, {
    ...options,
    objective: (p, batch, scope) => mixtureNll(scope.apply(p, batch.x), reshape(batch.y, [-1]), components),
    readouts: {
      params: { every, read: (p) => flatParams(p) },
      nll: { every, read: (_p, scope) => item(mixtureNll(scope.apply(train.x), y, components)) },
    },
  })
  progress(0.5)
  const meanNet = xavierParams(network('mean', components, width), keyFromPath(0, 'mdn', 'mean'))
  const meanFit = fit(meanNet, train, {
    ...options,
    loss: (prediction, target) => mse(prediction, target),
    readouts: {
      params: { every, read: (p) => flatParams(p) },
      mse: { every, read: (_p, scope) => item(mse(scope.apply(train.x), train.y)) },
    },
  })
  progress(1)
  const at = (r: { readonly value: unknown }) => toFlat(r.value as Value)
  const mixtureParams = mixtureFit.readouts['params'] ?? []
  const meanParams = meanFit.readouts['params'] ?? []
  const nll = mixtureFit.readouts['nll'] ?? []
  const meanMse = meanFit.readouts['mse'] ?? []
  const checkpoints = mixtureParams.map((r, i) => ({
    step: r.step,
    mixture: at(r),
    mean: at(meanParams[i] ?? r),
    nll: Number(nll[i]?.value ?? NaN),
    mse: Number(meanMse[i]?.value ?? NaN),
  }))
  return { input, data, std, checkpoints }
}
