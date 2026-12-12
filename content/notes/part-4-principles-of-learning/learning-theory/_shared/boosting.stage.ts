/**
 * The AdaBoost runs behind `BoostingMargins` (margins-and-norms) and `WeakToStrong` (pac-learning), in the site's stage
 * worker: two moons or two circles from omai-engine's datasets, `adaBoostClassifier` over decision trees, the per-round
 * weighted errors and training errors from the fit's run, and the vote after each round from
 * `stagedDecisionFunction`.
 */

import { generate } from 'omai-engine/data'
import { circles, moons } from 'omai-engine/datasets'
import { adaBoostClassifier } from 'omai-engine/ensembles'
import { keyFromPath } from 'omai-engine/random'
import { ecdf } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { metricSeries } from 'omai-engine/trace'
import { decisionTreeClassifier } from 'omai-engine/trees'

/** The two datasets: moons at random angles along the arcs, or circles with the inner radius half the outer. */
export type Shape = 'moons' | 'circles'

/** Rounds at which the vote is scored: about 40, spread evenly on a log scale. */
const checkpoints = (rounds: number) => {
  const out = new Set<number>()
  for (let i = 0; i <= 40; i++) out.add(Math.max(1, Math.round(Math.exp((i / 40) * Math.log(rounds)))))
  return [...out].sort((a, b) => a - b)
}

/** The steps of an empirical CDF as a polyline: a riser at each distinct value. */
function steps(values: number[], probabilities: number[]) {
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i < values.length; i++) {
    x.push(values[i], values[i])
    y.push(i === 0 ? 0 : probabilities[i - 1], probabilities[i])
  }
  return { x, y }
}

/** A sample of n points of the shape with input noise, from keyFromPath(0, path, seed, part). */
function draw(shape: Shape, n: number, noise: number, path: string, seed: number, part: string) {
  const key = keyFromPath(0, path, seed, part)
  const data =
    shape === 'moons'
      ? generate(moons, { knobs: { n, noise, spacing: 'random' }, key }).data
      : generate(circles, { knobs: { n, noise, factor: 0.5 }, key }).data
  return { x: data.x, y: toFlat(data.y) }
}

/** AdaBoost (SAMME) with `rounds` trees of depth `depth`, its run's series and its vote after each round. */
function boost(train: ReturnType<typeof draw>, rounds: number, depth: number) {
  const fitted = adaBoostClassifier({
    nEstimators: rounds,
    estimator: decisionTreeClassifier({ maxDepth: depth }),
  }).fit({ x: train.x, y: train.y })
  const run = fitted.run
  // Step s of the run is the round s + 1 (the first member is round 1).
  const trainingError = metricSeries(run, 'boost/trainingError')
  const weighted = metricSeries(run, 'boost/error')
  const learned = fitted.params.members.length
  // The fit's run keeps no stop message: fewer members than rounds means AdaBoost stopped early, on a member with
  // no weighted error (a perfect member) or on one no better than chance.
  const lastError = weighted.values[weighted.values.length - 1]
  const stopped = learned >= rounds ? null : lastError === 0 ? 'perfect' : 'chance'
  return {
    fitted,
    learned,
    trainIndex: trainingError.steps.map((s) => s + 1),
    trainError: trainingError.values,
    weighted: weighted.values,
    stopped,
  }
}

/** The share of points whose label differs from the sign of the two-class margin d (class 1 when d > 0). */
const errorOf = (margins: Float64Array, labels: readonly number[]) =>
  labels.filter((y, i) => (margins[i] > 0 ? 1 : 0) !== y).length / labels.length

/** Settings of the margins figure. */
export interface MarginsInput {
  readonly data: Shape
  readonly noise: number
  readonly depth: number
  readonly rounds: number
  readonly seed: number
}

/** The margin distribution after one round: the CDF steps, the smallest margin and the share at most 0.1. */
export interface MarginDistribution {
  readonly round: number
  readonly curve: { readonly x: number[]; readonly y: number[] }
  readonly smallest: number
  readonly belowTenth: number
}

/** What the margins figure draws: trees kept, margin distributions, staged test errors and the training errors. */
export interface MarginsRun {
  readonly learned: number
  readonly distributions: MarginDistribution[]
  readonly errorRounds: number[]
  readonly testError: number[]
  readonly trainIndex: number[]
  readonly trainError: number[]
}

/** Rounds at which the margin distribution is drawn, before the last round. */
const SNAPSHOTS = [5, 50]

/**
 * AdaBoost with trees of the given depth on 300 training points, scored on 2,000 fresh points. The normalised margin
 * y f(x) of a training point is (vote for its label − vote against) / (total vote): half the staged two-class margin,
 * signed by the label.
 */
export function boostingMargins(input: MarginsInput): MarginsRun {
  const { data, noise, depth, rounds, seed } = input
  const train = draw(data, 300, noise, 'boosting-margins', seed, 'train')
  const test = draw(data, 2000, noise, 'boosting-margins', seed, 'test')
  const b = boost(train, rounds, depth)
  const onTrain = b.fitted.stagedDecisionFunction?.(train.x) ?? []
  const onTest = b.fitted.stagedDecisionFunction?.(test.x) ?? []
  const at = [...SNAPSHOTS.filter((r) => r < b.learned), b.learned]
  const distributions = at.map((r) => {
    const d = onTrain[r - 1] ?? new Float64Array(train.y.length)
    const m = train.y.map((y, i) => ((2 * y - 1) * d[i]) / 2)
    const cdf = ecdf(m)
    return {
      round: r,
      curve: steps(toFlat(cdf.quantiles), toFlat(cdf.probabilities)),
      smallest: Math.min(...m),
      belowTenth: m.filter((v) => v <= 0.1).length / m.length,
    }
  })
  const errorRounds = checkpoints(b.learned)
  return {
    learned: b.learned,
    distributions,
    errorRounds,
    testError: errorRounds.map((r) => errorOf(onTest[r - 1] ?? new Float64Array(test.y.length), test.y)),
    trainIndex: b.trainIndex,
    trainError: b.trainError,
  }
}

/** Settings of the weak-to-strong figure. */
export interface StumpsInput {
  readonly data: Shape
  readonly noise: number
  readonly rounds: number
  readonly seed: number
}

/** What the weak-to-strong figure draws: each stump's weighted error, the vote's errors, and whether it stopped early. */
export interface StumpsRun {
  readonly weighted: number[]
  readonly trainIndex: number[]
  readonly trainError: number[]
  readonly at: number[]
  readonly testError: number[]
  readonly learned: number
  readonly stopped: string | null
}

/** AdaBoost with decision stumps on 200 training points, the vote scored on 2,000 fresh points. */
export function weakToStrong(input: StumpsInput): StumpsRun {
  const { data, noise, rounds, seed } = input
  const train = draw(data, 200, noise, 'weak-strong', seed, 'train')
  const test = draw(data, 2000, noise, 'weak-strong', seed, 'test')
  const b = boost(train, rounds, 1)
  const onTest = b.fitted.stagedDecisionFunction?.(test.x) ?? []
  const at = checkpoints(b.learned)
  return {
    weighted: b.weighted,
    trainIndex: b.trainIndex,
    trainError: b.trainError,
    at,
    testError: at.map((r) => errorOf(onTest[r - 1] ?? new Float64Array(test.y.length), test.y)),
    learned: b.learned,
    stopped: b.stopped,
  }
}
