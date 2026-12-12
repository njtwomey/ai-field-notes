/**
 * The seeded studies of the selection-bias figures, run in the stage worker: unnested against nested cross-validation
 * on pure-noise data (`nestedOnNoise`), the best of J cross-validation scores against J (`bestOfJ`) and the two loops
 * of one nested cross-validation (`nestedFolds`). Each composes omai's searches (`gridSearchCV` through
 * `pairSearch`, `nestedCrossValidation`) on the feature-pair problem of `featurePairs`, and returns plain arrays.
 */
import { nestedCrossValidation, stratifiedKFold } from 'omai-engine/learn/model-selection'
import { keyFromPath } from 'omai-engine/random'
import { mean } from 'omai-engine/stats'
import { featurePairs, pairCandidate, pairGrid, pairSearch, trueAccuracy } from './featurePairs'
import { expectedNormalMaximum } from './gaussianMaximum'

type Progress = (fraction: number) => void

export interface NestedOnNoiseInput {
  readonly candidates: number
  readonly n: number
  readonly replicates: number
  readonly seed: number
}

/** Per replicate data set: the best CV accuracy of one search (unnested) and the nested estimate of the search. */
export function nestedOnNoise(input: NestedOnNoiseInput, progress: Progress): { unnested: number; nested: number }[] {
  const { candidates, n, replicates, seed } = input
  return Array.from({ length: replicates }, (_, r) => {
    progress(r / replicates)
    const path = ['nested-on-noise', seed, 'replicate', r]
    const data = featurePairs([...path, 'train'], { n, pairs: candidates, separation: 0 })
    // Unnested: the best mean of one search over all rows. Nested: the mean outer score of the whole search.
    const unnested = pairSearch(candidates, data, {
      cv: stratifiedKFold(5, { shuffle: true }),
      refit: false,
      key: keyFromPath(0, ...path, 'unnested'),
    })
    const nested = nestedCrossValidation(pairCandidate, pairGrid(candidates), data, {
      outerCv: stratifiedKFold(5, { shuffle: true }),
      innerCv: stratifiedKFold(5, { shuffle: true }),
      scoring: 'accuracy',
      key: keyFromPath(0, ...path, 'nested'),
    })
    return { unnested: unnested.bestScore, nested: nested.mean }
  })
}

export interface BestOfJInput {
  readonly n: number
  readonly candidates: number
  readonly separation: number
  readonly replicates: number
  readonly seed: number
  /** Fresh rows for each winner's true accuracy. */
  readonly testRows: number
}

export interface BestOfJRun {
  /** Every candidate's mean CV accuracy. */
  readonly scores: number[]
  /** The best of the first J scores, J = 1, 2, … */
  readonly best: number[]
  /** The true accuracy of the candidate that is best among the first J. */
  readonly truthOfWinner: number[]
}

/**
 * Per replicate: every candidate scored once by stratified 5-fold CV, the best of the first J scores for every J, and
 * the true accuracy of each winner refitted on all rows; with E max of J standard normals for J = 1 … candidates.
 */
export function bestOfJ(input: BestOfJInput, progress: Progress): { runs: BestOfJRun[]; eMax: number[] } {
  const { n, candidates, separation, replicates, seed, testRows } = input
  const runs = Array.from({ length: replicates }, (_, r) => {
    progress(r / (replicates + 1))
    const path = ['best-of-j-scores', seed, 'replicate', r]
    const train = featurePairs([...path, 'train'], { n, pairs: candidates, separation })
    const test = featurePairs([...path, 'test'], { n: testRows, pairs: candidates, separation })
    const result = pairSearch(candidates, train, {
      cv: stratifiedKFold(5, { shuffle: true }),
      refit: false,
      key: keyFromPath(0, ...path, 'cv'),
    })
    const scores = [...(result.meanTestScore.accuracy ?? [])]
    // The best of the first J scores, and which candidate it is, for J = 1, 2, …
    const best: number[] = []
    const winner: number[] = []
    scores.forEach((v, j) => {
      const better = j === 0 || v > best[j - 1]
      best.push(better ? v : best[j - 1])
      winner.push(better ? j : winner[j - 1])
    })
    // The true accuracy of each distinct winner, refitted on all rows.
    const truth = new Map<number, number>()
    for (const j of new Set(winner)) truth.set(j, trueAccuracy(j, train, test))
    return { scores, best, truthOfWinner: winner.map((j) => truth.get(j) ?? Number.NaN) }
  })
  const eMax = Array.from({ length: candidates }, (_, j) => expectedNormalMaximum(j + 1))
  return { runs, eMax }
}

export interface NestedFoldsInput {
  readonly n: number
  readonly pairs: number
  readonly separation: number
  readonly outerK: number
  readonly innerK: number
  readonly seed: number
  readonly testRows: number
}

/** A train and test split as plain row numbers. */
export interface PlainFold {
  readonly train: number[]
  readonly test: number[]
}

/** One outer fold: its rows, the inner folds (rows of the data), the candidate chosen and both scores. */
export interface OuterFold {
  readonly fold: PlainFold
  readonly inner: PlainFold[]
  readonly j: number
  /** The best mean inner cross-validation accuracy, which chose candidate j. */
  readonly innerScore: number
  /** The accuracy of the chosen candidate, refitted on the fold's training rows, on its outer test rows. */
  readonly outerScore: number
}

export interface NestedFoldsResult {
  readonly perFold: OuterFold[]
  /** The candidate the search picks on all rows, and its true accuracy. */
  readonly chosen: number
  readonly truth: number
  readonly unnestedScore: number
  readonly nestedScore: number
}

const plain = (f: { readonly train: ArrayLike<number>; readonly test: ArrayLike<number> }): PlainFold => ({
  train: Array.from(f.train),
  test: Array.from(f.test),
})

/**
 * omai's nested cross-validation of the pair search (outer and inner stratified folds, with each outer fold's inner
 * folds and best inner score), the unnested estimate (the best mean of one search over all rows with the inner
 * splitter) and the true accuracy of the search refitted on all rows, measured on fresh rows.
 */
export function nestedFolds(input: NestedFoldsInput, progress: Progress): NestedFoldsResult {
  const { n, pairs, separation, outerK, innerK, seed, testRows } = input
  const path = ['nested-folds', seed]
  const train = featurePairs([...path, 'train'], { n, pairs, separation })
  const test = featurePairs([...path, 'test'], { n: testRows, pairs, separation })
  progress(0.1)
  const nested = nestedCrossValidation(pairCandidate, pairGrid(pairs), train, {
    outerCv: stratifiedKFold(outerK, { shuffle: true }),
    innerCv: stratifiedKFold(innerK, { shuffle: true }),
    scoring: 'accuracy',
    key: keyFromPath(0, ...path, 'cv', 'nested'),
  })
  progress(0.8)
  const perFold = nested.folds.map((fold, f) => ({
    fold: plain(fold),
    inner: (nested.innerFolds[f] ?? []).map(plain),
    j: Number(nested.chosen[f]?.['j']),
    innerScore: nested.innerBestScores[f] ?? Number.NaN,
    outerScore: nested.scores[f] ?? Number.NaN,
  }))
  const unnested = pairSearch(pairs, train, {
    cv: stratifiedKFold(innerK, { shuffle: true }),
    refit: false,
    key: keyFromPath(0, ...path, 'cv', 'unnested'),
  })
  const chosen = unnested.bestParams['j'] as number
  return {
    perFold,
    chosen,
    truth: trueAccuracy(chosen, train, test),
    unnestedScore: unnested.bestScore,
    nestedScore: mean(perFold.map((f) => f.outerScore)),
  }
}
