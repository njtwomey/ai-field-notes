/**
 * A DeepSurv-style network (Katzman et al. 2018) trained with omai-engine: a multilayer perceptron (`mlp`) maps the
 * features to a risk score, and `fit` minimises the negative Cox partial log-likelihood of the scores (omai's `coxLoss`,
 * Breslow ties) by full-batch Adam with weight decay. Breslow's baseline on the trained scores turns them into
 * survival curves. A linear Cox model (omai's `coxPh`) is fitted to the same data for comparison.
 */
import { xy } from 'omai-engine/data'
import { fit, mlp, type Params } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import {
  baselineHazardAt,
  breslowBaseline,
  coxData,
  coxLoss,
  coxLossPlan,
  coxPh,
  coxPredictSurvival,
} from 'omai-engine/survival'
import { add, mul, reshape, square, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { simulateCohort, trueSurvival } from './cohorts'

/** Tied times are handled as in Breslow's estimator, as the linear Cox model below. */
const BRESLOW = { ties: 'breslow' } as const

/** Input of {@link trainDeepSurv}. */
export interface DeepSurvInput {
  readonly n: number
  readonly hidden: number
  readonly epochs: number
  readonly learningRate: number
  readonly weightDecay: number
  readonly seed: number
}

/** The subjects whose survival curves the figure draws: both features at plus or minus 0.8. */
export const PROFILES: number[][] = [
  [0.8, 0.8],
  [0.8, -0.8],
]

/** Result of {@link trainDeepSurv}: losses per epoch, survival curves on a grid and test concordance inputs. */
export interface DeepSurvResult {
  readonly trainLoss: number[]
  readonly testLoss: number[]
  readonly grid: number[]
  /** curves[profile]: truth, linear Cox and network survival on the grid. */
  readonly curves: { truth: number[]; cox: number[]; network: number[] }[]
  /** Risk scores of the test cohort under Cox and the network, with its times and events. */
  readonly test: { time: number[]; event: number[]; cox: number[]; network: number[] }
  readonly coxBeta: number[]
  /** The network's score on a 21 x 21 grid of (x1, x2) in [-1, 1]^2, row-major with x2 varying fastest. */
  readonly surface: number[]
}

const lossesOf = (records: readonly { value: number | Value }[] | undefined): number[] =>
  (records ?? []).map((r) => (typeof r.value === 'number' ? r.value : (toFlat(r.value)[0] ?? Number.NaN)))

/** Simulate the interaction cohort, fit linear Cox and the network, and evaluate both. */
export function trainDeepSurv(input: DeepSurvInput, progress: (fraction: number) => void = () => {}): DeepSurvResult {
  const train = simulateCohort({ n: input.n, scenario: 'interaction', censoringRate: 0.05, seed: input.seed })
  const test = simulateCohort({ n: input.n, scenario: 'interaction', censoringRate: 0.05, seed: input.seed + 1000 })
  const net = mlp([2, input.hidden, input.hidden, 1], { key: keyFromPath(input.seed, 23) })
  const xTrain = tensor(train.x)
  const xTest = tensor(test.x)
  const planTrain = coxLossPlan(train.time, train.event)
  const planTest = coxLossPlan(test.time, test.event)
  const scores = (params: Params, x: Value, n: number): Value => reshape(net.apply(params, x), [n])
  let calls = 0
  const run = fit(net, xy(train.x, train.time), {
    objective: (params: Params) => {
      calls++
      if (calls % 10 === 0) progress(Math.min(1, calls / input.epochs))
      return coxLoss(scores(params, xTrain, input.n), planTrain, BRESLOW)
    },
    readouts: {
      train: { every: 1, read: (params: Params) => coxLoss(scores(params, xTrain, input.n), planTrain, BRESLOW) },
      test: { every: 1, read: (params: Params) => coxLoss(scores(params, xTest, input.n), planTest, BRESLOW) },
    },
    penalty: (params: Params) => {
      let total: Value = tensor(0)
      for (const layer of Object.values(params)) {
        const w = (layer as Params)['weight'] as Value | undefined
        if (w !== undefined) total = add(total, sum(square(w)))
      }
      return mul(total, input.weightDecay / 2)
    },
    optimizer: adam({ learningRate: input.learningRate }),
    epochs: input.epochs,
    key: keyFromPath(input.seed, 29),
  })
  const etaTrain = toFlat(scores(net.params, xTrain, input.n))
  const etaTest = toFlat(scores(net.params, xTest, input.n))
  const baseline = breslowBaseline(etaTrain, train.time, train.event)
  const cox = coxPh(coxData(train.time, train.event, train.x), { ties: 'breslow' })
  const grid = Array.from({ length: 61 }, (_, k) => k * 0.25)
  const h0 = grid.map((t) => baselineHazardAt({ baseline }, t))
  const profileScores = toFlat(scores(net.params, tensor(PROFILES), PROFILES.length))
  const curves = PROFILES.map((x, k) => ({
    truth: trueSurvival('interaction', x, grid),
    cox: coxPredictSurvival(cox, x, grid),
    network: h0.map((h) => Math.exp(-h * Math.exp(profileScores[k] ?? 0))),
  }))
  const cells = Array.from({ length: 21 * 21 }, (_, i) => [-1 + 0.1 * Math.floor(i / 21), -1 + 0.1 * (i % 21)])
  const surface = toFlat(scores(net.params, tensor(cells), cells.length))
  return {
    trainLoss: lossesOf(run.readouts['train']),
    testLoss: lossesOf(run.readouts['test']),
    grid,
    curves,
    test: {
      time: test.time,
      event: test.event,
      cox: test.x.map((x) => (x[0] ?? 0) * (cox.beta[0] ?? 0) + (x[1] ?? 0) * (cox.beta[1] ?? 0)),
      network: etaTest,
    },
    coxBeta: [...cox.beta],
    surface,
  }
}
