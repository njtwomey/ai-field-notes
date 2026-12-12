/**
 * The out-of-bag and importance study of the forest figures: a regression forest grown by omai on Friedman's first
 * problem with one extra, uninformative, ID-like feature; its out-of-bag and test error as trees are added, and its
 * impurity and permutation importances.
 */
import { oobCurve, randomForestRegressor } from 'omai-engine/ensembles'
import { permutationImportance } from 'omai-engine/explain'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { treeOutputs } from 'omai-engine/trees'
import { friedmanRows } from './histogram'

export type ImportanceInput = { trees: number; cardinality: number; n: number; seed: number }

export type ImportanceResult = {
  /** Out-of-bag and test mean squared error after the first B trees, B = 1..trees (NaN while under two rows are out of bag). */
  oob: number[]
  test: number[]
  /** Per feature (x1..x10, then the ID-like feature): impurity importance (sums to one) and permutation importance. */
  impurity: number[]
  permutation: number[]
  permutationSd: number[]
  /** The ID-like feature's number of distinct values in the training rows. */
  distinct: number
}

/**
 * Append a feature with `cardinality` equally likely values (codes 0..cardinality-1, spread over [0, 1]) that is
 * independent of everything else.
 */
function withId(rows: number[][], cardinality: number, g: Generator): number[][] {
  const u = toFlat(g.uniform([rows.length]))
  return rows.map((r, i) => [...r, Math.floor(u[i] * cardinality) / Math.max(1, cardinality - 1)])
}

/**
 * Grow the forest (omai's `randomForestRegressor`), read its out-of-bag error after each tree (omai's `oobCurve`),
 * accumulate the test predictions tree by tree, and compute permutation importance on the test rows with omai's
 * `permutationImportance` (three shuffles per feature, drop in R²).
 */
export function importanceStudy(input: ImportanceInput, progress: (f: number) => void = () => {}): ImportanceResult {
  const g = new Generator(keyFromPath(input.seed, 41))
  const trainRows = friedmanRows(input.n, input.seed, 42)
  const testRows = friedmanRows(600, input.seed, 43)
  const train = { x: withId(trainRows.x, input.cardinality, g), y: trainRows.y }
  const test = { x: withId(testRows.x, input.cardinality, g), y: testRows.y }
  const fitted = randomForestRegressor({ nEstimators: input.trees, maxFeatures: 4 }).fit(train, {
    key: keyFromPath(input.seed, 44),
  })
  progress(0.4)
  const oob = oobCurve(fitted, train)
  const testSum = new Float64Array(test.y.length)
  const testErr: number[] = []
  fitted.params.trees.forEach((tree, t) => {
    const onTest = toFlat(treeOutputs(tree, test.x))
    let te = 0
    for (let i = 0; i < test.y.length; i++) {
      testSum[i] += onTest[i]
      te += (testSum[i] / (t + 1) - test.y[i]) ** 2
    }
    testErr.push(te / test.y.length)
  })
  progress(0.6)
  const perm = permutationImportance(fitted, test, { nRepeats: 3, scoring: 'r2', key: keyFromPath(input.seed, 45) })
  progress(1)
  return {
    oob,
    test: testErr,
    impurity: [...fitted.featureImportances],
    permutation: [...perm.mean],
    permutationSd: [...perm.std],
    distinct: new Set(train.x.map((r) => r[r.length - 1])).size,
  }
}
