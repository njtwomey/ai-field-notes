/**
 * Gradient boosting of the Cox partial likelihood (Ridgeway 1999; scikit-survival's GradientBoostingSurvivalAnalysis)
 * composed from omai-engine calls: each round takes the gradient of the partial log-likelihood with respect to the
 * current risk scores, the martingale residuals (omai's `coxScoreDerivatives`, Breslow ties), fits omai's
 * `decisionTreeRegressor` to them by least squares, and adds the tree times a learning rate to the scores. omai's
 * `gradientBoostingSurvival` takes a Newton step in each leaf instead of the residuals' mean, which the note's worked
 * example does not, so the loop stays here.
 */
import { concordanceIndex, coxData, coxLossPlan, coxPh, coxScoreDerivatives } from 'omai-engine/survival'
import { toFlat } from 'omai-engine/tensor'
import { decisionTreeRegressor } from 'omai-engine/trees'
import { law, simulateCohort } from './cohorts'

/** Hyperparameters of {@link boostCox}. */
export interface BoostOptions {
  readonly rounds: number
  readonly learningRate: number
  readonly maxDepth: number
  readonly minLeaf: number
}

/** A boosted Cox model: the trees' predictions on whatever rows were asked for, and the loss per round. */
export interface BoostedCox {
  /** Scores of the training rows and of each extra set of rows, after every round (round 0 is all zeros). */
  readonly trainLoss: number[]
  readonly testLoss: number[]
  /** Scores of the prediction rows after the last round. */
  readonly predictions: number[][]
}

/**
 * Boost on the training cohort, track the partial-likelihood loss per event on a test cohort, and score extra row
 * sets (a grid for a figure) with the final model.
 */
export function boostCox(
  train: { x: number[][]; time: number[]; event: number[] },
  test: { x: number[][]; time: number[]; event: number[] },
  rowSets: number[][][],
  options: BoostOptions,
  progress: (fraction: number) => void = () => {},
): BoostedCox {
  const planTrain = coxLossPlan(train.time, train.event)
  const planTest = coxLossPlan(test.time, test.event)
  const tree = decisionTreeRegressor({ maxDepth: options.maxDepth, minSamplesLeaf: options.minLeaf, record: 0 })
  let eta = train.x.map(() => 0)
  let etaTest = test.x.map(() => 0)
  const sets = rowSets.map((rows) => rows.map(() => 0))
  const trainLoss: number[] = []
  const testLoss: number[] = []
  // The loss per event: minus the partial log-likelihood over the number of events.
  const lossOf = (scores: number[], plan: typeof planTrain) =>
    -coxScoreDerivatives(scores, plan).logLikelihood / plan.events
  for (let r = 0; r <= options.rounds; r++) {
    const derivatives = coxScoreDerivatives(eta, planTrain)
    trainLoss.push(-derivatives.logLikelihood / planTrain.events)
    testLoss.push(lossOf(etaTest, planTest))
    if (r === options.rounds) break
    // The gradient of the log-likelihood in the scores: the martingale residuals (one unit per event).
    const residual = Array.from(derivatives.gradient)
    const fitted = tree.fit({ x: train.x, y: residual })
    const step = (rows: number[][]) => toFlat(fitted.predict(rows)).map((v) => options.learningRate * v)
    const a = step(train.x)
    eta = eta.map((v, i) => v + (a[i] ?? 0))
    const b = step(test.x)
    etaTest = etaTest.map((v, i) => v + (b[i] ?? 0))
    rowSets.forEach((rows, s) => {
      const c = step(rows)
      sets[s] = (sets[s] ?? []).map((v, i) => v + (c[i] ?? 0))
    })
    if (r % 10 === 0) progress(r / options.rounds)
  }
  return { trainLoss, testLoss, predictions: sets }
}

/** Input of {@link boostStudy}. */
export interface BoostStudyInput {
  readonly n: number
  readonly rounds: number
  readonly learningRate: number
  readonly maxDepth: number
  readonly seed: number
}

/** Result of {@link boostStudy}. */
export interface BoostStudyResult {
  /** x1 values of the grid (x2 = 0). */
  readonly grid: number[]
  /** Log relative risk along the grid, each centred to mean zero over it. */
  readonly truth: number[]
  readonly cox: number[]
  readonly boosted: number[]
  readonly trainLoss: number[]
  readonly testLoss: number[]
  readonly concordance: { cox: number; boosted: number; truth: number }
  readonly coxBeta: number[]
}

const centred = (v: readonly number[]) => {
  const m = v.reduce((a, b) => a + b, 0) / Math.max(1, v.length)
  return v.map((u) => u - m)
}

/** Boosted Cox against linear Cox (omai's `coxPh`) on the U-shaped cohort, scored by Harrell's C on a test cohort. */
export function boostStudy(input: BoostStudyInput, progress: (fraction: number) => void = () => {}): BoostStudyResult {
  const train = simulateCohort({ n: input.n, scenario: 'u-shaped', censoringRate: 0.05, seed: input.seed, range: 1.5 })
  const test = simulateCohort({
    n: input.n,
    scenario: 'u-shaped',
    censoringRate: 0.05,
    seed: input.seed + 1000,
    range: 1.5,
  })
  const grid = Array.from({ length: 61 }, (_, k) => -1.5 + 0.05 * k)
  const rows = grid.map((v) => [v, 0])
  const boosted = boostCox(
    train,
    test,
    [rows, test.x],
    { rounds: input.rounds, learningRate: input.learningRate, maxDepth: input.maxDepth, minLeaf: 10 },
    progress,
  )
  const cox = coxPh(coxData(train.time, train.event, train.x))
  const linear = (x: readonly number[]) => (x[0] ?? 0) * (cox.beta[0] ?? 0) + (x[1] ?? 0) * (cox.beta[1] ?? 0)
  return {
    grid,
    truth: centred(rows.map((x) => law('u-shaped', x).logHazardRatio)),
    cox: centred(rows.map(linear)),
    boosted: centred(boosted.predictions[0] ?? []),
    trainLoss: boosted.trainLoss,
    testLoss: boosted.testLoss,
    concordance: {
      cox: concordanceIndex(test.time, test.event, test.x.map(linear)).concordance,
      boosted: concordanceIndex(test.time, test.event, boosted.predictions[1] ?? []).concordance,
      truth: concordanceIndex(
        test.time,
        test.event,
        test.x.map((x) => law('u-shaped', x).logHazardRatio),
      ).concordance,
    },
    coxBeta: [...cox.beta],
  }
}
