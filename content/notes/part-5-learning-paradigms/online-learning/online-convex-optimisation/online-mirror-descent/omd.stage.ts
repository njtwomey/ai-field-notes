/**
 * The online mirror descent study of the figure, run in the stage worker: Bernoulli expert losses on the probability
 * simplex, the engine's `exponentiatedGradient` (mirror descent with the negative entropy) beside its
 * `onlineGradientDescent` with a Euclidean projection onto the simplex (`projectSimplex`), each run by `runOnline`
 * against the best expert; and the regret of both, each with its worst-case step, as the number of experts grows.
 */
import {
  exponentiatedGradient,
  linearLosses,
  onlineGradientDescent,
  type OnlineLearner,
  projectSimplex,
} from 'omai-engine/optim'
import { toFlat } from 'omai-engine/tensor'
import { expertLosses, regretTrace } from '../_shared/online'

export interface OmdInput {
  readonly eta: number
  readonly rounds: number
  readonly gap: number
  readonly switching: boolean
  readonly seed: number
}

export interface OmdResult {
  readonly ogdPlays: number[][]
  readonly egPlays: number[][]
  readonly ogdRegret: number[]
  readonly egRegret: number[]
}

export interface OmdSweep {
  readonly experts: number[]
  readonly ogd: number[]
  readonly eg: number[]
}

const toSimplex = (x: Float64Array) => Float64Array.from(toFlat(projectSimplex(x)))

/**
 * Projected online gradient descent on the simplex. The engine learner starts at 0, outside the simplex; playing the
 * projection of its state gives the same iterates as starting at the uniform point, because projection onto the
 * simplex ignores shifts along the all-ones direction.
 */
function simplexGradientDescent(eta: number): OnlineLearner<{ readonly x: Float64Array }> {
  const inner = onlineGradientDescent({ learningRate: eta, project: toSimplex })
  return { ...inner, name: 'simplexGradientDescent', play: (s) => toSimplex(inner.play(s)) }
}

/** Runs both learners with the same step on three experts. */
export function omdStudy(input: OmdInput): OmdResult {
  const matrix = expertLosses({
    experts: 3,
    rounds: input.rounds,
    gap: input.gap,
    switching: input.switching,
    seed: input.seed,
  })
  const losses = linearLosses(matrix)
  const ogd = regretTrace(simplexGradientDescent(input.eta), losses, 3, undefined, true)
  const eg = regretTrace(exponentiatedGradient({ learningRate: input.eta }), losses, 3, undefined, true)
  return { ogdPlays: ogd.plays, egPlays: eg.plays, ogdRegret: ogd.regret, egRegret: eg.regret }
}

const EXPERTS = [2, 4, 8, 16, 32, 64, 128]

/**
 * Regret after T rounds against the number of experts N, each learner with the step its worst-case bound picks:
 * eta = D / (G sqrt T) with D = sqrt 2 and G = sqrt N for gradient descent, eta = sqrt(8 ln N / T) for the entropy.
 */
export function omdSweep(input: OmdInput, progress: (fraction: number) => void): OmdSweep {
  const out: OmdSweep = { experts: EXPERTS, ogd: [], eg: [] }
  EXPERTS.forEach((n, i) => {
    const matrix = expertLosses({
      experts: n,
      rounds: input.rounds,
      gap: input.gap,
      switching: input.switching,
      seed: input.seed,
    })
    const losses = linearLosses(matrix)
    const ogd = regretTrace(
      simplexGradientDescent(Math.SQRT2 / Math.sqrt(n * input.rounds)),
      losses,
      n,
      undefined,
      true,
    )
    const eg = regretTrace(
      exponentiatedGradient({ learningRate: Math.sqrt((8 * Math.log(n)) / input.rounds) }),
      losses,
      n,
      undefined,
      true,
    )
    out.ogd.push(ogd.regret[ogd.regret.length - 1] ?? 0)
    out.eg.push(eg.regret[eg.regret.length - 1] ?? 0)
    progress((i + 1) / EXPERTS.length)
  })
  return out
}
