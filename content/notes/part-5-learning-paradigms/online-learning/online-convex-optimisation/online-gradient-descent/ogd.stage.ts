/**
 * The online gradient descent study of the figure, run in the stage worker: distance losses on the unit disc, the
 * comparator in hindsight, and the engine's `onlineGradientDescent` with a constant step and with the anytime steps
 * D / (G sqrt t), each run by `runOnline`.
 */
import { onlineGradientDescent } from 'omai-engine/optim'
import { distanceStream, regretTrace } from '../_shared/online'

export interface OgdInput {
  readonly eta: number
  /** D / G: the anytime steps are anytimeScale / sqrt(t). */
  readonly anytimeScale: number
  readonly rounds: number
  readonly centres: readonly (readonly [number, number])[]
  readonly spread: number
  readonly seed: number
}

export interface OgdResult {
  readonly targets: number[][]
  readonly comparator: number[]
  readonly constantPlays: number[][]
  readonly anytimePlays: number[][]
  readonly constantRegret: number[]
  readonly anytimeRegret: number[]
}

/** Runs both step-size rules on one stream. */
export function ogdStudy(input: OgdInput): OgdResult {
  const stream = distanceStream({
    rounds: input.rounds,
    centres: input.centres,
    spread: input.spread,
    seed: input.seed,
  })
  const constant = regretTrace(
    onlineGradientDescent({ learningRate: input.eta, radius: 1 }),
    stream.losses,
    2,
    stream.comparator,
  )
  const anytime = regretTrace(
    onlineGradientDescent({ learningRate: (t) => input.anytimeScale / Math.sqrt(t), radius: 1 }),
    stream.losses,
    2,
    stream.comparator,
  )
  return {
    targets: stream.targets,
    comparator: stream.comparator,
    constantPlays: constant.plays,
    anytimePlays: anytime.plays,
    constantRegret: constant.regret,
    anytimeRegret: anytime.regret,
  }
}
