import { type LearnData } from 'omai-engine/learn'
import {
  correctedResampledTTest,
  crossValidate,
  fiveByTwoCvFTest,
  fiveByTwoCvTTest,
  kFold,
  repeated,
  resampledTTest,
  shuffleSplit,
  type Splitter,
} from 'omai-engine/learn/model-selection'
import { accuracyScore } from 'omai-engine/metrics'
import { keyFromPath, normal, split, type Key } from 'omai-engine/random'
import { mcnemar } from 'omai-engine/stats/tests'
import { toFlat } from 'omai-engine/tensor'
import { decisionTreeClassifier } from 'omai-engine/trees'

/**
 * Two learners that are equally good by construction. The inputs are two standard normals and the class is 1 when the
 * radius, plus noise, exceeds its median (a circular boundary, so the problem looks the same after any rotation).
 * Learner A is a depth-4 decision tree on the inputs; learner B is the same tree on the inputs rotated by 45°, plus
 * Gaussian noise of standard deviation `handicap` on each rotated input. With `handicap` 0 the two learners have the
 * same expected accuracy at every training size, so the null hypothesis of every test holds exactly; on any one
 * sample, one of them fits better.
 */

/** The median of the radius of a standard bivariate normal, √(2 ln 2), so the classes are about balanced. */
const MEDIAN_RADIUS = 1.1774
const RADIUS_NOISE = 0.3
const DEPTH = 4
export const learner = decisionTreeClassifier({ maxDepth: DEPTH })

/** One view of the rows: the two inputs of each row and its class. */
export type View = LearnData & { x: number[][]; y: number[] }

export type Pair = {
  /** The data as learner A sees them. */
  a: View
  /** The same rows as learner B sees them. */
  b: View
}

/** n rows of the circle problem, as learners A and B see them. */
export function drawPair(k: Key, n: number, handicap: number): Pair {
  const [kx, ke, kz] = split(k, 3)
  const x = toFlat(normal(kx, [n, 2]))
  const e = toFlat(normal(ke, [n]))
  const z = toFlat(normal(kz, [n, 2]))
  const y = Array.from({ length: n }, (_, i) =>
    Math.hypot(x[2 * i], x[2 * i + 1]) + RADIUS_NOISE * e[i] > MEDIAN_RADIUS ? 1 : 0,
  )
  const r = Math.SQRT1_2
  const rows = Array.from({ length: n }, (_, i) => [x[2 * i], x[2 * i + 1]])
  const rotated = Array.from({ length: n }, (_, i) => [
    r * (x[2 * i] - x[2 * i + 1]) + handicap * z[2 * i],
    r * (x[2 * i] + x[2 * i + 1]) + handicap * z[2 * i + 1],
  ])
  return { a: { x: rows, y }, b: { x: rotated, y } }
}

/** Accuracy of A minus accuracy of B on each split; both learners see the same splits (the same key). */
export function differences(pair: Pair, splitter: Splitter, k: Key): number[] {
  const a = crossValidate(learner, pair.a, { cv: splitter, scoring: 'accuracy', key: k }).testScores['accuracy']
  const b = crossValidate(learner, pair.b, { cv: splitter, scoring: 'accuracy', key: k }).testScores['accuracy']
  return a.map((v, i) => v - b[i])
}

/**
 * The tests of the Type I error study (after Dietterich, 1998): McNemar's test on a hold-out third (`mcnemar`), the
 * paired t-test on one 10-fold cross-validation (`cvT`) and on r repeats of it (`resampledT`), the corrected
 * resampled t-test on the r repeats (`corrected`), and the 5×2cv t-test (`fiveByTwoT`) and combined F test
 * (`combinedF`).
 */
export const TYPE_I_TESTS = ['mcnemar', 'cvT', 'resampledT', 'corrected', 'fiveByTwoT', 'combinedF'] as const
export type TypeITest = (typeof TYPE_I_TESTS)[number]

/** The tests in display order, with their labels and their two-line axis labels (narrow panels have little room per bar). */
export const TESTS: readonly { key: TypeITest; label: string; axis: string }[] = [
  { key: 'mcnemar', label: 'McNemar', axis: 'McNemar\nhold-out' },
  { key: 'cvT', label: 't, 10-fold', axis: 't\n10-fold' },
  { key: 'resampledT', label: 't, r×10-fold', axis: 't\nr×10-fold' },
  { key: 'corrected', label: 'corrected t', axis: 'corrected\nt' },
  { key: 'fiveByTwoT', label: '5×2cv t', axis: '5×2cv\nt' },
  { key: 'combinedF', label: '5×2cv F', axis: '5×2cv\nF' },
]

const FOLDS = 10
/** Fresh rows on which each learner, fitted to all n rows, is scored for the true difference. */
const FRESH = 2000

/** One simulated data set of the Type I error study: every test's p-value. */
export interface TypeIReplicate {
  /** The p-value of each test. */
  p: Record<TypeITest, number>
  /** The naive paired t-test's p-value after 1, …, r repeats of 10-fold cross-validation. */
  naiveByRepeats: number[]
  /** The corrected resampled t-test's p-value after 1, …, r repeats. */
  correctedByRepeats: number[]
  /** A's minus B's accuracy on 2000 fresh rows, each learner fitted to all n rows. */
  trueDifference: number
}

/** The study's design: rows per data set, repeats r of 10-fold cross-validation (1 to 10) and B's input noise. */
export interface TypeIOptions {
  n: number
  repeats: number
  handicap: number
}

/** McNemar's test of A against B on one random hold-out third of the rows, both trained on the other two thirds. */
function holdoutMcnemar(pair: Pair, k: Key): number {
  const [fold] = shuffleSplit(1, { testSize: 1 / 3 }).split({ n: pair.a.y.length }, k)
  const rows = (v: View, idx: Int32Array): View => ({
    x: Array.from(idx, (i) => v.x[i]),
    y: Array.from(idx, (i) => v.y[i]),
  })
  const predict = (v: View) => toFlat(learner.fit(rows(v, fold.train)).predict(rows(v, fold.test).x))
  const pa = predict(pair.a)
  const pb = predict(pair.b)
  // statsmodels' layout: [[both correct, only A correct], [only B correct, both wrong]].
  const table = [
    [0, 0],
    [0, 0],
  ]
  Array.from(fold.test, (row, i) => {
    const y = pair.a.y[row]
    table[pa[i] === y ? 0 : 1][pb[i] === y ? 0 : 1] += 1
  })
  return mcnemar(table).pValue
}

/**
 * Every test on data set `index` of the study rooted at `root`: the rows from `(root, index, 'data')`, the r repeats
 * of 10-fold cross-validation from `'cv'`, the 5×2 folds from `'5x2'`, McNemar's hold-out third from `'holdout'` and
 * the fresh rows from `'fresh'`. Both learners always see the same splits. Costs 20r + 24 tree fits.
 */
export function typeIErrorReplicate(
  root: string,
  index: number,
  { n, repeats, handicap }: TypeIOptions,
): TypeIReplicate {
  const keyOf = (part: string) => keyFromPath(0, root, index, part)
  const pair = drawPair(keyOf('data'), n, handicap)
  const nTrain = (n * (FOLDS - 1)) / FOLDS
  const nTest = n / FOLDS
  const cv = differences(pair, repeated(kFold(FOLDS, { shuffle: true }), repeats), keyOf('cv'))
  const naiveByRepeats: number[] = []
  const correctedByRepeats: number[] = []
  for (let r = 1; r <= repeats; r++) {
    const d = cv.slice(0, r * FOLDS)
    naiveByRepeats.push(resampledTTest(d).pValue)
    correctedByRepeats.push(correctedResampledTTest(d, { nTrain, nTest }).pValue)
  }
  const f = differences(pair, repeated(kFold(2, { shuffle: true }), 5), keyOf('5x2'))
  const fresh = drawPair(keyOf('fresh'), FRESH, handicap)
  const accuracy = (train: View, test: View) => accuracyScore(test.y, learner.fit(train).predict(test.x)).estimate.value
  return {
    p: {
      mcnemar: holdoutMcnemar(pair, keyOf('holdout')),
      cvT: naiveByRepeats[0],
      resampledT: naiveByRepeats[repeats - 1],
      corrected: correctedByRepeats[repeats - 1],
      fiveByTwoT: fiveByTwoCvTTest(f).pValue,
      combinedF: fiveByTwoCvFTest(f).pValue,
    },
    naiveByRepeats,
    correctedByRepeats,
    trueDifference: accuracy(pair.a, fresh.a) - accuracy(pair.b, fresh.b),
  }
}
