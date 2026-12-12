/**
 * The parameter-free study of the figure, run in the stage worker: absolute losses on the real line, the KT coin
 * bettor (`coinBetting`, the sub-chapter's stand-in) beside the engine's `onlineGradientDescent` with a constant step,
 * each run by the engine's `runOnline`; and the regret of gradient descent over a grid of step sizes.
 */
import { onlineGradientDescent } from 'omai-engine/optim'
import { coinBetting, coinBettingBound } from '../_shared/coin-betting'
import { absoluteStream, regretTrace } from '../_shared/online'

export interface CoinInput {
  readonly eta: number
  readonly target: number
  readonly spread: number
  readonly rounds: number
  readonly initialWealth: number
  readonly seed: number
}

export interface CoinResult {
  readonly targets: number[]
  readonly comparator: number
  readonly coinPlays: number[]
  readonly ogdPlays: number[]
  readonly coinRegret: number[]
  readonly ogdRegret: number[]
}

export interface CoinSweep {
  readonly etas: number[]
  readonly ogd: number[]
  readonly coin: number
  readonly bound: number
  readonly comparator: number
}

/** Runs both learners on one stream. */
export function coinStudy(input: CoinInput): CoinResult {
  const stream = absoluteStream(input)
  const u = [stream.comparator]
  const coin = regretTrace(coinBetting({ initialWealth: input.initialWealth }), stream.losses, 1, u)
  const ogd = regretTrace(onlineGradientDescent({ learningRate: input.eta }), stream.losses, 1, u)
  return {
    targets: stream.targets,
    comparator: stream.comparator,
    coinPlays: coin.plays.map((p) => p[0] ?? 0),
    ogdPlays: ogd.plays.map((p) => p[0] ?? 0),
    coinRegret: coin.regret,
    ogdRegret: ogd.regret,
  }
}

const ETAS = Array.from({ length: 21 }, (_, k) => Math.pow(10, -3 + (5 * k) / 20))

/** Final regret of gradient descent for 21 step sizes from 0.001 to 100, and of the coin bettor once. */
export function coinSweep(input: CoinInput, progress: (fraction: number) => void): CoinSweep {
  const stream = absoluteStream(input)
  const u = [stream.comparator]
  const coin = regretTrace(coinBetting({ initialWealth: input.initialWealth }), stream.losses, 1, u)
  const ogd = ETAS.map((eta, i) => {
    const r = regretTrace(onlineGradientDescent({ learningRate: eta }), stream.losses, 1, u).regret
    progress((i + 1) / ETAS.length)
    return r[r.length - 1] ?? 0
  })
  return {
    etas: ETAS,
    ogd,
    coin: coin.regret[coin.regret.length - 1] ?? 0,
    bound: coinBettingBound(input.rounds, Math.abs(stream.comparator), input.initialWealth),
    comparator: stream.comparator,
  }
}
