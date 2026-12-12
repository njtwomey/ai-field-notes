/**
 * Studies for the note on missing values and categorical splits, built on omai's split search: impurity decrease of a
 * root split on a feature with missing values when the missing rows go left, go right or follow a surrogate split, and
 * the binary splits of a categorical feature, by mean-target order and by exhaustive search.
 */
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import {
  decisionTreeClassifier,
  impurityOf,
  partitionRows,
  searchSplits,
  splitProblem,
  type SplitProblem,
  treeData,
} from 'omai-engine/trees'

const GROW = {
  criterion: 'gini' as const,
  splitter: 'best' as const,
  minSamplesSplit: 2,
  minSamplesLeaf: 1,
  minWeightFractionLeaf: 0,
  maxFeatures: 'all' as const,
  minImpurityDecrease: 0,
}

export type Mechanism = 'MCAR' | 'MNAR'

export type MissingInput = { n: number; rate: number; mechanism: Mechanism; seed: number }

export type MissingSample = { x: number[][]; y: number[] }

/**
 * Rows (x1, x2, x3): x1 uniform on [0, 1], x2 = x1 plus Gaussian noise of sd 0.15, x3 uniform noise; P(y = 1) is 0.15
 * for x1 ≤ 0.5 and 0.85 above. x1 is missing (NaN) with probability `rate` for every row (MCAR), or with probability
 * 2·rate·x1 capped at 1, so more often where x1 is large (MNAR).
 */
export function missingSample(input: MissingInput, part: number): MissingSample {
  const g = new Generator(keyFromPath(input.seed, 51, part))
  const u = toFlat(g.uniform([input.n, 4]))
  const z = toFlat(g.normal([input.n]))
  const x: number[][] = []
  const y: number[] = []
  for (let i = 0; i < input.n; i++) {
    const x1 = u[4 * i]
    const p = x1 > 0.5 ? 0.85 : 0.15
    const miss = input.mechanism === 'MCAR' ? input.rate : Math.min(1, 2 * input.rate * x1)
    x.push([u[4 * i + 3] < miss ? Number.NaN : x1, x1 + 0.15 * z[i], u[4 * i + 1]])
    y.push(u[4 * i + 2] < p ? 1 : 0)
  }
  return { x, y }
}

/**
 * The best surrogate of a primary split `x[primary] <= t` on another feature: the threshold s and direction (x ≤ s or
 * x > s sends left) whose routing agrees most often with the primary split on the rows where both features are
 * present. CART keeps a surrogate only when it agrees more often than sending every row to the primary split's larger
 * side ("go with the majority"); otherwise missing rows go to that side.
 */
export function surrogateSplit(
  x: readonly (readonly number[])[],
  rows: readonly number[],
  primary: { feature: number; threshold: number },
  feature: number,
): { threshold: number; flip: boolean; agreement: number; majority: number; majorityLeft: boolean } {
  const both = rows.filter((i) => !Number.isNaN(x[i][primary.feature]) && !Number.isNaN(x[i][feature]))
  const left = both.map((i) => x[i][primary.feature] <= primary.threshold)
  const nLeft = left.filter(Boolean).length
  const order = both.map((_, k) => k).sort((a, b) => x[both[a]][feature] - x[both[b]][feature])
  // Sweep thresholds of the surrogate: after k rows, those k go left; agreement = left-and-primary-left + right-and-primary-right.
  let best = { threshold: Number.NEGATIVE_INFINITY, flip: false, agreement: -1 }
  let leftAgree = 0
  for (let k = 0; k < order.length; k++) {
    if (left[order[k]]) leftAgree += 1
    const next = order[k + 1]
    const v = x[both[order[k]]][feature]
    if (next !== undefined && x[both[next]][feature] === v) continue
    const rightAgree = order.length - (k + 1) - (nLeft - leftAgree)
    const same = (leftAgree + rightAgree) / order.length
    const threshold = next === undefined ? v : (v + x[both[next]][feature]) / 2
    if (same > best.agreement) best = { threshold, flip: false, agreement: same }
    if (1 - same > best.agreement) best = { threshold, flip: true, agreement: 1 - same }
  }
  const majorityLeft = 2 * nLeft >= both.length
  return { ...best, majority: Math.max(nLeft, both.length - nLeft) / Math.max(1, both.length), majorityLeft }
}

export type RootCurves = {
  thresholds: number[]
  missingLeft: number[]
  missingRight: number[]
  surrogate: number[]
  /** omai's searchSplits on x1: the best threshold, where it sends missing rows, and its decrease. */
  engine: { threshold: number; missingLeft: boolean; decrease: number }
  missingCount: number
  /** Class-1 fraction among rows with x1 missing, and among all rows. */
  missingRate1: number
  rate1: number
}

function problemOf(sample: MissingSample, categorical?: readonly number[]): SplitProblem {
  return splitProblem(
    treeData({ x: sample.x, y: sample.y }, true, 'missing-values-and-categorical-splits'),
    GROW,
    categorical,
  )
}

/**
 * Root impurity decrease (Gini, weighted by node fraction as scikit-learn's) of every threshold of x1, with the rows
 * missing x1 sent left, sent right, or routed by the best surrogate split on x2.
 */
export function rootCurves(sample: MissingSample): RootCurves {
  const problem = problemOf(sample)
  const n = sample.y.length
  const all = Int32Array.from({ length: n }, (_, i) => i)
  const parent = impurityOf(problem, all)
  const decrease = (left: ArrayLike<number>, right: ArrayLike<number>) =>
    left.length === 0 || right.length === 0
      ? Number.NaN
      : parent - (left.length / n) * impurityOf(problem, left) - (right.length / n) * impurityOf(problem, right)
  const present = [...new Set(sample.x.map((r) => r[0]).filter((v) => !Number.isNaN(v)))].sort((a, b) => a - b)
  const thresholds = present.slice(1).map((v, k) => (v + present[k]) / 2)
  const missing = sample.x.flatMap((r, i) => (Number.isNaN(r[0]) ? [i] : []))
  const missingLeft: number[] = []
  const missingRight: number[] = []
  const surrogate: number[] = []
  for (const threshold of thresholds) {
    const l = partitionRows(problem, all, { feature: 0, threshold }, true)
    const r = partitionRows(problem, all, { feature: 0, threshold }, false)
    missingLeft.push(decrease(l.leftRows, l.rightRows))
    missingRight.push(decrease(r.leftRows, r.rightRows))
    const s = surrogateSplit(sample.x, Array.from(all), { feature: 0, threshold }, 1)
    const useSurrogate = s.agreement > s.majority
    const goesLeft = (i: number) => (useSurrogate ? sample.x[i][1] <= s.threshold !== s.flip : s.majorityLeft)
    const left = r.leftRows.length ? Array.from(r.leftRows) : []
    const right = Array.from(r.rightRows).filter((i) => !Number.isNaN(sample.x[i][0]))
    for (const i of missing) (goesLeft(i) ? left : right).push(i)
    surrogate.push(decrease(left, right))
  }
  const best = searchSplits(problem, all, [0], { splitter: 'best', record: 0 }).best
  const rate1 = sample.y.reduce((a, v) => a + v, 0) / n
  const missingRate1 = missing.length ? missing.reduce((a, i) => a + sample.y[i], 0) / missing.length : Number.NaN
  return {
    thresholds,
    missingLeft,
    missingRight,
    surrogate,
    engine: {
      threshold: best?.threshold ?? Number.NaN,
      missingLeft: best?.missingLeft ?? false,
      decrease: best?.decrease ?? Number.NaN,
    },
    missingCount: missing.length,
    missingRate1,
    rate1,
  }
}

export type TreeComparison = { native: number; meanImputed: number; indicator: number }

/**
 * Test accuracy of depth-limited omai trees trained and tested with the same missingness: missing values passed as
 * NaN (each split learns where they go), replaced by the training mean of x1, and replaced by the mean with a
 * missingness indicator added as a fourth feature.
 */
export function compareTrees(train: MissingSample, test: MissingSample, depth: number): TreeComparison {
  const present = train.x.map((r) => r[0]).filter((v) => !Number.isNaN(v))
  const mean = present.reduce((a, v) => a + v, 0) / Math.max(1, present.length)
  const impute = (s: MissingSample, indicator: boolean) =>
    s.x.map((r) => {
      const m = Number.isNaN(r[0])
      const row = [m ? mean : r[0], r[1], r[2]]
      return indicator ? [...row, m ? 1 : 0] : row
    })
  const accuracy = (xTrain: number[][], xTest: number[][]) => {
    const tree = decisionTreeClassifier({ maxDepth: depth, record: 0 }).fit({ x: xTrain, y: train.y })
    const pred = toFlat(tree.predict(xTest))
    return pred.reduce((a, p, i) => a + (p === test.y[i] ? 1 : 0), 0) / test.y.length
  }
  return {
    native: accuracy(train.x, test.x),
    meanImputed: accuracy(impute(train, false), impute(test, false)),
    indicator: accuracy(impute(train, true), impute(test, true)),
  }
}

export type CategoricalInput = { levels: number; n: number; seed: number }

export type CategoricalStudy = {
  /** Per level (by code): rows and fraction of class 1. */
  counts: number[]
  rates: number[]
  /** Level codes sorted by their fraction of class 1. */
  order: number[]
  /** Decrease of the split sending the first k levels of `order` left, k = 1..levels-1. */
  prefix: number[]
  /** Best over all 2^(levels-1) - 1 subsets, and the subset (codes sent left). */
  exhaustive: { decrease: number; left: number[]; checked: number }
  /** Best one-level-against-the-rest split (what a tree on one-hot columns can do in one split). */
  oneVsRest: number
  /** Best threshold on the codes in their arbitrary order (ordinal or label encoding). */
  ordinal: number
  /** omai's searchSplits on the feature declared categorical. */
  engine: { decrease: number; left: number[] }
}

/**
 * A categorical feature with `levels` equally likely levels, each with its own probability of class 1 drawn
 * uniformly from [0.05, 0.95]; every binary split of its levels scored by Gini decrease.
 */
export function categoricalStudy(input: CategoricalInput): CategoricalStudy {
  const g = new Generator(keyFromPath(input.seed, 61))
  const p = toFlat(g.uniform([input.levels])).map((u) => 0.05 + 0.9 * u)
  const u = toFlat(g.uniform([input.n, 2]))
  const x = Array.from({ length: input.n }, (_, i) => [Math.min(input.levels - 1, Math.floor(u[2 * i] * input.levels))])
  const y = x.map((r, i) => (u[2 * i + 1] < p[r[0]] ? 1 : 0))
  const problem = problemOf({ x, y }, [0])
  const all = Int32Array.from({ length: input.n }, (_, i) => i)
  const parent = impurityOf(problem, all)
  const score = (left: number[]) => {
    const s = partitionRows(problem, all, { feature: 0, threshold: 0, categories: left }, false)
    if (s.leftRows.length === 0 || s.rightRows.length === 0) return Number.NaN
    return (
      parent -
      (s.leftRows.length / input.n) * impurityOf(problem, s.leftRows) -
      (s.rightRows.length / input.n) * impurityOf(problem, s.rightRows)
    )
  }
  const counts = new Array<number>(input.levels).fill(0)
  const ones = new Array<number>(input.levels).fill(0)
  x.forEach((r, i) => {
    counts[r[0]] += 1
    ones[r[0]] += y[i]
  })
  const rates = counts.map((c, k) => (c ? ones[k] / c : Number.NaN))
  const order = rates.map((_, k) => k).sort((a, b) => rates[a] - rates[b])
  const prefix = order.slice(0, -1).map((_, k) => score(order.slice(0, k + 1)))
  // Subsets containing the last level are the complements of those that do not: fix it on the right.
  let exhaustive = { decrease: Number.NEGATIVE_INFINITY, left: [] as number[], checked: 0 }
  for (let mask = 1; mask < 2 ** (input.levels - 1); mask++) {
    const left = Array.from({ length: input.levels - 1 }, (_, k) => k).filter((k) => mask & (1 << k))
    const d = score(left)
    exhaustive.checked += 1
    if (d > exhaustive.decrease) exhaustive = { ...exhaustive, decrease: d, left }
  }
  const oneVsRest = Math.max(...counts.map((_, k) => score([k])).filter((v) => !Number.isNaN(v)))
  const ordinal = Math.max(
    ...counts
      .slice(0, -1)
      .map((_, k) => score(Array.from({ length: k + 1 }, (_, j) => j)))
      .filter((v) => !Number.isNaN(v)),
  )
  const best = searchSplits(problem, all, [0], { splitter: 'best', record: 0 }).best
  return {
    counts,
    rates,
    order,
    prefix,
    exhaustive,
    oneVsRest,
    ordinal,
    engine: { decrease: best?.decrease ?? Number.NaN, left: [...(best?.categories ?? [])] },
  }
}
