/**
 * The comparison study of the example, run in the stage worker: one stream of logistic losses with sparse, drifting
 * features, and four omai-engine learners on it (`onlineGradientDescent`, `onlineAdagrad`, `onlineNewtonStep`,
 * `ftrl`), each run by `runOnline` against the logistic fit to the whole stream; and the final regret of each over a
 * sweep of sparsity exponents.
 */
import {
  ftrl,
  onlineAdagrad,
  onlineGradientDescent,
  onlineNewtonStep,
  type OnlineLearner,
  type OnlineLoss,
} from 'omai-engine/optim'
import { logisticStream, regretTrace } from '../_shared/online'

export interface CompareInput {
  readonly dim: number
  readonly rounds: number
  readonly sparsity: number
  readonly drift: number
  /** OGD's steps are ogdRate / sqrt(t). */
  readonly ogdRate: number
  readonly adagradEta: number
  readonly onsGamma: number
  /** FTRL's regulariser scale is ftrlRate / sqrt(t). */
  readonly ftrlRate: number
  readonly seed: number
}

export interface CompareTraces {
  readonly ogd: number[]
  readonly adagrad: number[]
  readonly ons: number[]
  readonly ftrl: number[]
  readonly comparatorNorm: number
  readonly comparatorMax: number
}

export interface CompareSweep {
  readonly sparsity: number[]
  readonly ogd: number[]
  readonly adagrad: number[]
  readonly ons: number[]
  readonly ftrl: number[]
}

/** The ball every learner but AdaGrad plays in, and the half-width of AdaGrad's box. */
const BALL = 20
const BOX = 10
const SWEEP = [0, 0.5, 1, 1.5, 2, 2.5]

function runAll(input: CompareInput, losses: readonly OnlineLoss[], comparator: number[]) {
  const { dim, ogdRate, adagradEta, onsGamma, ftrlRate } = input
  const run = <S>(learner: OnlineLearner<S>) => regretTrace(learner, losses, dim, comparator).regret
  return {
    ogd: run(onlineGradientDescent({ learningRate: (t) => ogdRate / Math.sqrt(t), radius: BALL })),
    adagrad: run(onlineAdagrad({ eta: adagradEta, radius: BOX })),
    ons: run(onlineNewtonStep({ gamma: onsGamma, epsilon: 1, radius: BALL })),
    ftrl: run(ftrl({ learningRate: (t) => ftrlRate / Math.sqrt(t), radius: BALL })),
  }
}

/** Runs the four learners on the chosen stream. */
export function compareTraces(input: CompareInput): CompareTraces {
  const stream = logisticStream(input)
  return {
    ...runAll(input, stream.losses, stream.comparator),
    comparatorNorm: Math.hypot(...stream.comparator),
    comparatorMax: Math.max(...stream.comparator.map(Math.abs)),
  }
}

/** The final regret of each learner over a sweep of sparsity exponents (the input's own sparsity is ignored). */
export function compareSweep(input: CompareInput, progress: (fraction: number) => void): CompareSweep {
  const out = {
    sparsity: SWEEP,
    ogd: [] as number[],
    adagrad: [] as number[],
    ons: [] as number[],
    ftrl: [] as number[],
  }
  SWEEP.forEach((sparsity, i) => {
    const stream = logisticStream({ ...input, sparsity })
    const r = runAll(input, stream.losses, stream.comparator)
    out.ogd.push(r.ogd[r.ogd.length - 1] ?? 0)
    out.adagrad.push(r.adagrad[r.adagrad.length - 1] ?? 0)
    out.ons.push(r.ons[r.ons.length - 1] ?? 0)
    out.ftrl.push(r.ftrl[r.ftrl.length - 1] ?? 0)
    progress((i + 1) / SWEEP.length)
  })
  return out
}
