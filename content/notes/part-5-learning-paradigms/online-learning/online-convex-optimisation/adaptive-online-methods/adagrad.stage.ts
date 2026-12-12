/**
 * The AdaGrad study of the figure, run in the stage worker: linear losses with sparse sign gradients on the box
 * [-1, 1]^d, the engine's `onlineAdagrad` beside its `onlineGradientDescent` with a fixed step (projected onto the box
 * by `projectBox`), each run by `runOnline`, and the two data-dependent bounds (`adagradRegretBound` for AdaGrad).
 */
import { adagradRegretBound, onlineAdagrad, onlineGradientDescent, projectBox } from 'omai-engine/optim'
import { toFlat } from 'omai-engine/tensor'
import { regretTrace, sparseSignStream } from '../_shared/online'

export interface AdagradInput {
  readonly dim: number
  readonly rounds: number
  readonly exponent: number
  readonly pull: number
  /** OGD's step as a multiple of the best fixed step in hindsight, D_2 / sqrt(sum_t |g_t|^2). */
  readonly ogdScale: number
  /** AdaGrad's base step eta. */
  readonly adagradEta: number
  readonly seed: number
}

export interface AdagradResult {
  readonly ogdRegret: number[]
  readonly adagradRegret: number[]
  readonly ogdWeights: number[]
  readonly adagradWeights: number[]
  readonly comparator: number[]
  readonly counts: number[]
  /** The step OGD used. */
  readonly ogdEta: number
  /** D_2 sqrt(sum_t |g_t|^2), OGD's bound at the best fixed step. */
  readonly ogdBound: number
  /** sqrt(2) D_inf sum_i |g_(1:T,i)|_2, from the engine. */
  readonly adagradBound: number
}

const clip = (x: Float64Array) => Float64Array.from(toFlat(projectBox(x, -1, 1)))

/** Runs both learners on one stream. */
export function adagradStudy(input: AdagradInput): AdagradResult {
  const { dim, rounds, exponent, pull, ogdScale, adagradEta, seed } = input
  const stream = sparseSignStream({ dim, rounds, exponent, pull, seed })
  const squared = stream.gradients.reduce((a, g) => a + g.reduce((b, v) => b + v * v, 0), 0)
  const d2 = 2 * Math.sqrt(dim)
  const ogdEta = (ogdScale * d2) / Math.sqrt(Math.max(1, squared))
  const ogd = regretTrace(
    onlineGradientDescent({ learningRate: ogdEta, project: clip }),
    stream.losses,
    dim,
    stream.comparator,
  )
  const ada = regretTrace(onlineAdagrad({ radius: 1, eta: adagradEta }), stream.losses, dim, stream.comparator)
  return {
    ogdRegret: ogd.regret,
    adagradRegret: ada.regret,
    ogdWeights: ogd.plays[ogd.plays.length - 1] ?? [],
    adagradWeights: ada.plays[ada.plays.length - 1] ?? [],
    comparator: stream.comparator,
    counts: stream.counts,
    ogdEta,
    ogdBound: d2 * Math.sqrt(squared),
    adagradBound: adagradRegretBound(stream.gradients, 2),
  }
}
