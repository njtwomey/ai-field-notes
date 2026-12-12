/**
 * The cost-complexity pruning study of the tree-pruning figure, on omai's trees: a classification tree grown to purity on
 * noisy two moons, its weakest-link path (`costComplexityPath`), the subtree at any penalty (`pruneTree`), and the
 * penalty chosen by stratified five-fold cross-validation with the one-standard-error rule.
 */
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { splitIndices, stratifiedKFold } from 'omai-engine/learn/model-selection'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import {
  costComplexityPath,
  decisionTreeClassifier,
  type FittedTree,
  leafCount,
  predictTree,
  pruneTree,
} from 'omai-engine/trees'

export type Rows = { x: number[][]; y: number[] }

/** n two-moons points with Gaussian noise of the given standard deviation, as plain rows. */
export function moonRows(n: number, noise: number, seed: number, part: number): Rows {
  const data = generate(moons, { knobs: { n, noise }, key: keyFromPath(seed, part) }).data
  const flat = toFlat(data.x)
  return { x: Array.from({ length: n }, (_, i) => [flat[2 * i], flat[2 * i + 1]]), y: Array.from(toFlat(data.y)) }
}

/** The fraction of rows a tree misclassifies. */
export function errorRate(tree: FittedTree, rows: Rows): number {
  const p = toFlat(predictTree(tree, rows.x))
  let wrong = 0
  for (let i = 0; i < p.length; i++) if (p[i] !== rows.y[i]) wrong += 1
  return p.length ? wrong / p.length : 0
}

export type PruningInput = { n: number; noise: number; seed: number }

export type PruningStudy = {
  train: Rows
  /** The tree grown until every leaf is pure (Gini criterion). */
  tree: FittedTree
  /** The weakest-link path: the penalty at which each subtree becomes optimal, its total leaf Gini impurity R(T) and its leaves. */
  alphas: number[]
  impurities: number[]
  leaves: number[]
  /** Misclassification rate of each subtree of the path on the training rows and on 2000 fresh rows. */
  trainError: number[]
  testError: number[]
  /** Cross-validated error at each subtree's representative penalty (the geometric mean of its interval), and its standard error. */
  cvAlphas: number[]
  cvError: number[]
  cvSe: number[]
  /** Indices into the path: the lowest cross-validated error, and the largest penalty within one standard error of it. */
  best: number
  oneSe: number
}

/**
 * Grow a tree to purity on n noisy two-moons points, read its pruning path, and score each subtree on fresh data and by
 * stratified five-fold cross-validation: each fold grows its own tree, prunes it at the full-data path's representative
 * penalties, and counts its errors on the held-out fold.
 */
export function pruningStudy(input: PruningInput): PruningStudy {
  const train = moonRows(input.n, input.noise, input.seed, 1)
  const test = moonRows(2000, input.noise, input.seed, 2)
  const tree = decisionTreeClassifier({}).fit(train, { key: keyFromPath(input.seed, 3) }).params
  const path = costComplexityPath(tree)
  const alphas = [...path.alphas]
  const subtrees = alphas.map((a) => pruneTree(tree, a))
  const cvAlphas = alphas.map((a, k) => (k + 1 < alphas.length ? Math.sqrt(Math.max(a, 1e-12) * alphas[k + 1]) : a))
  const folds = splitIndices(
    stratifiedKFold(5, { shuffle: true }),
    { n: train.y.length, y: train.y },
    keyFromPath(input.seed, 4),
  )
  const perFold = folds.map((f, j) => {
    const pick = (idx: Int32Array): Rows => ({
      x: Array.from(idx, (i) => train.x[i]),
      y: Array.from(idx, (i) => train.y[i]),
    })
    const grown = decisionTreeClassifier({}).fit(pick(f.train), { key: keyFromPath(input.seed, 5, j) }).params
    const held = pick(f.test)
    return cvAlphas.map((a) => errorRate(pruneTree(grown, a), held))
  })
  const cvError = cvAlphas.map((_, k) => perFold.reduce((s, e) => s + e[k], 0) / perFold.length)
  const cvSe = cvAlphas.map((_, k) => {
    const m = cvError[k]
    const v = perFold.reduce((s, e) => s + (e[k] - m) ** 2, 0) / (perFold.length - 1)
    return Math.sqrt(v / perFold.length)
  })
  let best = 0
  cvError.forEach((e, k) => {
    if (e < cvError[best]) best = k
  })
  let oneSe = best
  cvError.forEach((e, k) => {
    if (k > oneSe && e <= cvError[best] + cvSe[best]) oneSe = k
  })
  return {
    train,
    tree,
    alphas,
    impurities: [...path.impurities],
    leaves: [...path.leaves],
    trainError: subtrees.map((t) => errorRate(t, train)),
    testError: subtrees.map((t) => errorRate(t, test)),
    cvAlphas,
    cvError,
    cvSe,
    best,
    oneSe,
  }
}

/** The index of the path's subtree that is optimal at penalty alpha: the last one whose penalty is at most alpha. */
export function subtreeAt(alphas: readonly number[], alpha: number): number {
  let k = 0
  alphas.forEach((a, i) => {
    if (a <= alpha) k = i
  })
  return k
}

/** The class each cell of a square grid gets from the tree pruned at alpha, rows bottom-up, and its leaf count. */
export function prunedRegions(
  tree: FittedTree,
  alpha: number,
  gx: readonly number[],
  gy: readonly number[],
): { z: number[][]; leaves: number } {
  const pruned = pruneTree(tree, alpha)
  const cells = gy.flatMap((b) => gx.map((a) => [a, b]))
  const p = toFlat(predictTree(pruned, cells))
  return { z: gy.map((_, r) => gx.map((_, c) => p[r * gx.length + c])), leaves: leafCount(pruned) }
}
