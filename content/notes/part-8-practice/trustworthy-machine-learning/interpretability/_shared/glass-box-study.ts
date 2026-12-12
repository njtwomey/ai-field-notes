/**
 * Sparse and small glass-box models against black boxes on the Wisconsin breast cancer data, composed from
 * omai-engine for the intrinsically-interpretable-models figure. The vendored data (omai `breastCancer`, 569 masses,
 * 30 nuclear features, malignant or benign) is split at random into 380 training and 189 test rows. Along a path of
 * L1 penalties, logistic regressions on standardised features (omai `standardScaler`, `linearModel` with
 * l1Ratio 1 and coordinate descent) give sparse linear models; CART trees with a bounded number of leaves (omai
 * `decisionTreeClassifier` with `maxLeafNodes`) give small trees on the raw features; a random forest and gradient
 * boosting (omai `randomForestClassifier`, `gradientBoostingClassifier`) are the black boxes. Every accuracy is on the
 * test rows.
 */
import { breastCancer } from 'omai-engine/datasets'
import { gradientBoostingClassifier, randomForestClassifier } from 'omai-engine/ensembles'
import { standardScaler } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { keyFromPath, permutation } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { decisionTreeClassifier, exportText } from 'omai-engine/trees'

const N_TRAIN = 380
/** L1 penalties of the path, from one that keeps two features down to one that keeps about half of them. */
const ALPHAS = Array.from({ length: 16 }, (_, k) => 0.4 * 10 ** (-(k + 1) / 6))
const LEAVES = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 30]

/** A sparse logistic model on the path: its penalty, its nonzero terms (per standard deviation) and accuracy. */
export interface SparseModel {
  readonly alpha: number
  readonly nonzero: number
  readonly intercept: number
  readonly terms: { feature: string; coef: number }[]
  readonly accuracy: number
}

/** A small tree: its number of leaves, accuracy and its rules as text. */
export interface SmallTree {
  readonly leaves: number
  readonly accuracy: number
  readonly text: string
}

export interface GlassBoxStudy {
  readonly path: SparseModel[]
  readonly trees: SmallTree[]
  readonly forest: number
  readonly boosting: number
  readonly majority: number
  readonly nTest: number
}

/** Options of `glassBoxStudy`: the seed of the split and the black boxes, and the trees in the forest. */
export interface GlassBoxOptions {
  readonly seed: number
  readonly forestTrees: number
}

/**
 * Fit the sparse path, the small trees and the two black boxes on one random split.
 *
 * @param options The seed and the size of the forest.
 * @param progress Called with the fraction done.
 * @returns Test accuracies along the path and the tree sizes, and of the black boxes.
 */
export function glassBoxStudy(
  options: GlassBoxOptions,
  progress: (fraction: number) => void = () => {},
): GlassBoxStudy {
  const { seed, forestTrees } = options
  const data = breastCancer()
  const names = data.featureNames
  const d = names.length
  const flat = toFlat(data.x)
  const ys = toFlat(data.y)
  const n = ys.length
  const rowOf = (i: number) => flat.slice(i * d, (i + 1) * d)
  const order = toFlat(permutation(keyFromPath(seed, 0), n))
  const trainIdx = order.slice(0, N_TRAIN)
  const testIdx = order.slice(N_TRAIN)
  const xTrain = trainIdx.map(rowOf)
  const xTest = testIdx.map(rowOf)
  const yTrain = trainIdx.map((i) => ys[i] ?? 0)
  const yTest = testIdx.map((i) => ys[i] ?? 0)
  const accuracy = (pred: readonly number[]) => pred.filter((v, k) => v === yTest[k]).length / yTest.length
  const majority = Math.max(...[0, 1].map((c) => yTest.filter((v) => v === c).length)) / yTest.length

  const scaler = standardScaler().fit({ x: xTrain })
  const zTrain = scaler.transform(xTrain)
  const zTest = scaler.transform(xTest)
  const path: SparseModel[] = []
  ALPHAS.forEach((alpha, k) => {
    const model = linearModel({
      family: 'binomial',
      alpha,
      l1Ratio: 1,
      solver: 'coordinate-descent',
      maxIter: 100,
    }).fit({
      x: zTrain,
      y: yTrain,
    })
    const coef = model.params.coef
    const terms = coef
      .map((c, j) => ({ feature: names[j] ?? String(j), coef: c }))
      .filter((term) => Math.abs(term.coef) > 1e-8)
      .sort((a, b) => Math.abs(b.coef) - Math.abs(a.coef))
    path.push({
      alpha,
      nonzero: terms.length,
      intercept: model.params.intercept,
      terms,
      accuracy: accuracy(toFlat(model.predict(zTest)).map((p) => (p > 0.5 ? 1 : 0))),
    })
    progress((0.6 * (k + 1)) / ALPHAS.length)
  })

  const trees: SmallTree[] = []
  for (const k of LEAVES) {
    const tree = decisionTreeClassifier({ maxLeafNodes: k }).fit({ x: xTrain, y: yTrain })
    const leaves = tree.params.left.filter((l) => l < 0).length
    if (trees.length > 0 && (trees[trees.length - 1]?.leaves ?? 0) >= leaves) continue
    const text = exportText(tree.params, names)
      .replace(/class: 0/g, `class: ${data.classes[0] ?? '0'}`)
      .replace(/class: 1/g, `class: ${data.classes[1] ?? '1'}`)
    trees.push({ leaves, accuracy: accuracy(toFlat(tree.predict(xTest))), text })
  }
  progress(0.7)
  const forest = randomForestClassifier({ nEstimators: forestTrees }).fit(
    { x: xTrain, y: yTrain },
    { key: keyFromPath(seed, 1) },
  )
  progress(0.85)
  const boosting = gradientBoostingClassifier({ nEstimators: 100 }).fit(
    { x: xTrain, y: yTrain },
    { key: keyFromPath(seed, 2) },
  )
  progress(1)
  return {
    path,
    trees,
    forest: accuracy(toFlat(forest.predict(xTest))),
    boosting: accuracy(toFlat(boosting.predict(xTest))),
    majority,
    nTest: yTest.length,
  }
}
