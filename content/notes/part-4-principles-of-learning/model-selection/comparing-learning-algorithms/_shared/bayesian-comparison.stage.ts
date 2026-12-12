import { kFold, repeated } from 'omai-engine/learn/model-selection'
import { accuracyScore } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { differences, drawPair, learner, type View } from './equalLearners'

/**
 * The data of the Bayesian comparison figure: the fold differences of 10 repeats of 10-fold cross-validation on one
 * simulated data set, and the true mean difference they estimate. Run in the stage worker.
 */

const FOLDS = 10
const REPEATS = 10
/** Training sets averaged for the true mean difference, and the fresh rows each is scored on. */
const TRUTH_SETS = 200
const FRESH = 2000

export interface ComparisonInput {
  n: number
  handicap: number
  seed: number
}

export interface Comparison extends ComparisonInput {
  /** A's minus B's accuracy on each of the 100 splits. */
  diffs: number[]
  /** A's minus B's expected accuracy when trained on 9n/10 rows, averaged over fresh training sets. */
  truth: number
}

/** The fold differences and the truth: about 2 s of tree fits at n = 200. */
export function bayesianComparison({ n, handicap, seed }: ComparisonInput): Comparison {
  const root = `comparing/bayesian/${seed}`
  const pair = drawPair(keyFromPath(0, root, 'data'), n, handicap)
  const diffs = differences(pair, repeated(kFold(FOLDS, { shuffle: true }), REPEATS), keyFromPath(0, root, 'cv'))
  const truthRoot = 'comparing/bayesian/truth'
  const fresh = drawPair(keyFromPath(0, truthRoot, 'fresh'), FRESH, handicap)
  const score = (data: View, train: View) => accuracyScore(data.y, learner.fit(train).predict(data.x)).estimate.value
  let total = 0
  for (let r = 0; r < TRUTH_SETS; r++) {
    const train = drawPair(keyFromPath(0, truthRoot, 'train', r), Math.round((n * (FOLDS - 1)) / FOLDS), handicap)
    total += score(fresh.a, train.a) - score(fresh.b, train.b)
  }
  return { n, handicap, seed, diffs, truth: total / TRUTH_SETS }
}
