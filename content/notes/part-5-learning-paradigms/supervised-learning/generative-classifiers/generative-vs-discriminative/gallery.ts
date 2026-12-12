/**
 * The data and the classifiers of the decision-regions gallery. Every classifier is wrapped to the same plain-array
 * interface: `decide` labels rows, `proba` (where the gallery shows posteriors) gives class probabilities, and the
 * k-NN and SVM entries expose the training rows the figure highlights.
 */
import { generate } from 'omai-engine/data'
import { circles, moons } from 'omai-engine/datasets'
import { gradientBoostingClassifier, adaBoostClassifier, randomForestClassifier } from 'omai-engine/ensembles'
import {
  gaussianNaiveBayes,
  kNeighboursClassifier,
  linearDiscriminant,
  oneVsRest,
  outputCode,
  quadraticDiscriminant,
} from 'omai-engine/learn'
import { linearModel, perceptron } from 'omai-engine/linear'
import { crammerSinger as crammerSingerLoss } from 'omai-engine/losses'
import { expit } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { lbfgs } from 'omai-engine/optim'
import { svc } from 'omai-engine/svm'
import {
  add,
  argmax,
  linspace,
  matmul,
  meshgrid,
  mul,
  square,
  sum,
  tensor,
  type Tensor,
  toArray,
  toFlat,
  type Value,
  zeros,
} from 'omai-engine/tensor'
import { decisionTreeClassifier } from 'omai-engine/trees'

export type Rows = number[][]

/** A fitted classifier on plain arrays. */
export type Classifier = {
  decide(x: Rows): number[]
  /** Class probabilities `[rows][classes]`, for the models whose posteriors the gallery reports. */
  proba?: (x: Rows) => Rows
  /** The training rows of the k nearest neighbours of a query (k-NN only). */
  neighbours?: (q: Rows) => number[]
  /** The training rows that are support vectors (SVM only). */
  supportVectors?: number[]
}

export type ClassifierEntry = {
  label: string
  family: 'generative' | 'discriminative'
  fit: (x: Rows, y: number[]) => Classifier
}

type Model = { predict: (x: Rows) => Tensor; predictProba?: (x: Rows) => Tensor }

const labelsOf = (m: Model) => (x: Rows) => toFlat(m.predict(x))
const probaOf = (m: Model) => (x: Rows) => (m.predictProba ? (toArray(m.predictProba(x)) as Rows) : [])
/** A classifier that reports labels only. */
const labelsOnly = (m: Model): Classifier => ({ decide: labelsOf(m) })
/** A classifier that reports labels and class probabilities. */
const withProba = (m: Model): Classifier => ({ decide: labelsOf(m), proba: probaOf(m) })

/**
 * The exhaustive code of Dietterich and Bakiri for k classes: 2^(k−1) − 1 columns; class 0 is all ones and class i
 * alternates runs of 2^(k−1−i) zeros and ones.
 */
function exhaustiveCode(k: number): number[][] {
  const width = 2 ** (k - 1) - 1
  return Array.from({ length: k }, (_, i) =>
    Array.from({ length: width }, (_, j) => (i === 0 ? 1 : Math.floor(j / 2 ** (k - 1 - i)) % 2)),
  )
}

// An l2 penalty on the summed log loss is omai's per-sample alpha = l2 / n.
const logistic = (n: number) => linearModel({ family: 'binomial', alpha: 0.1 / n })
// The RBF kernel exp(−|x − x'|² / (2 ℓ²)) with lengthscale ℓ = 0.7, as gamma = 1 / (2 ℓ²).
const RBF_GAMMA = 1 / (2 * 0.7 * 0.7)

/** Rows with a constant 1 appended, whose weights act as (regularised) biases. */
const withOne = (x: Rows) => tensor(x.map((r) => [...r, 1]))

/**
 * The Crammer–Singer multiclass linear SVM (scikit-learn's LinearSVC(multi_class='crammer_singer')): the primal
 * ½ Σ_k |w̃_k|² + C Σ_i max(0, 1 + max_{k≠yᵢ} w̃_kᵀx̃ᵢ − w̃_{yᵢ}ᵀx̃ᵢ), with a regularised bias as the weight of a
 * constant feature, minimised by omai's L-BFGS on omai's Crammer–Singer loss (LT-4: omai has no Crammer–Singer
 * estimator yet). Weights are (d + 1) × K, a column per class; a row is labelled by its largest score.
 */
function crammerSingerSvm(x: Rows, y: number[], C = 1): Classifier {
  const K = Math.max(...y) + 1
  const X = withOne(x)
  const objective = (p: { w: Value }) =>
    add(mul(sum(square(p.w)), 0.5), mul(crammerSingerLoss(matmul(X, p.w), y, { reduction: 'sum' }), C))
  const { x: fitted } = lbfgs(
    (q) => objective(q as { w: Value }),
    { w: zeros([x[0].length + 1, K]) },
    {
      maxIterations: 500,
    },
  )
  const w = (fitted as { w: Value }).w
  return { decide: (q) => Array.from(toFlat(argmax(matmul(withOne(q), w), 1))) }
}

export const CLASSIFIERS: Record<string, ClassifierEntry> = {
  // Generative models
  'naive-bayes': {
    label: 'Gaussian Naive Bayes (Generative)',
    family: 'generative',
    fit: (x, y) => withProba(gaussianNaiveBayes().fit({ x, y })),
  },
  lda: {
    label: 'Linear Discriminant Analysis (LDA, Generative)',
    family: 'generative',
    fit: (x, y) => withProba(linearDiscriminant().fit({ x, y })),
  },
  qda: {
    label: 'Quadratic Discriminant Analysis (QDA, Generative)',
    family: 'generative',
    fit: (x, y) => withProba(quadraticDiscriminant().fit({ x, y })),
  },
  // Discriminative models
  knn: {
    label: 'k-Nearest Neighbours (k = 7, Discriminative)',
    family: 'discriminative',
    fit: (x, y) => {
      const m = kNeighboursClassifier({ nNeighbors: 7 }).fit({ x, y })
      return { ...withProba(m), neighbours: (q) => [...(m.neighbours(q)[0]?.indices ?? [])] }
    },
  },
  logistic: {
    label: 'Multinomial Logistic Regression (Discriminative)',
    family: 'discriminative',
    fit: (x, y) => {
      const m = oneVsRest(logistic(x.length)).fit({ x, y })
      // One-versus-rest probabilities: each class's logistic probability, normalised across classes (one score [m]
      // for two classes, the second class's).
      const proba = (q: Rows): Rows => {
        const p = toArray(expit(m.decisionFunction(q))) as (number | number[])[]
        return p.map((r) => {
          const row = typeof r === 'number' ? [1 - r, r] : r
          const total = row.reduce((s, v) => s + v, 0)
          return row.map((v) => v / total)
        })
      }
      return { decide: labelsOf(m), proba }
    },
  },
  perceptron: {
    label: 'Perceptron (OvR, Discriminative)',
    family: 'discriminative',
    fit: (x, y) => labelsOnly(oneVsRest(perceptron({ maxEpochs: 50, shuffle: false })).fit({ x, y })),
  },
  svm: {
    label: 'Support Vector Machine (RBF kernel, SMO)',
    family: 'discriminative',
    fit: (x, y) => {
      const m = svc.with({ C: 1, kernel: 'rbf', gamma: RBF_GAMMA }).fit({ x, y })
      return { ...labelsOnly(m), supportVectors: [...m.params.supportIndex] }
    },
  },
  'crammer-singer': {
    label: 'Crammer–Singer Multiclass Linear SVM',
    family: 'discriminative',
    fit: (x, y) => crammerSingerSvm(x, y),
  },
  tree: {
    label: 'Decision Tree (max depth = 5)',
    family: 'discriminative',
    fit: (x, y) => withProba(decisionTreeClassifier({ maxDepth: 5 }).fit({ x, y })),
  },
  forest: {
    label: 'Random Forest (50 trees)',
    family: 'discriminative',
    fit: (x, y) =>
      withProba(
        randomForestClassifier({ nEstimators: 50, maxFeatures: 1 }).fit({ x, y }, { key: keyFromPath(0, 'forest') }),
      ),
  },
  adaboost: {
    label: 'AdaBoost (100 stumps)',
    family: 'discriminative',
    fit: (x, y) => labelsOnly(adaBoostClassifier({ nEstimators: 100 }).fit({ x, y })),
  },
  boosting: {
    label: 'Gradient Boosting (logistic loss, 60 stages)',
    family: 'discriminative',
    fit: (x, y) =>
      withProba(gradientBoostingClassifier({ nEstimators: 60, learningRate: 0.2, maxDepth: 2 }).fit({ x, y })),
  },
  ecoc: {
    label: 'Error-Correcting Output Codes (ECOC, exhaustive)',
    family: 'discriminative',
    fit: (x, y) => {
      const maxK = Math.max(2, ...y) + 1
      // L-BFGS: with two classes the third code column has every row in one class, where the default IRLS takes ~0.8 s.
      const base = linearModel({ family: 'binomial', alpha: 0.1 / x.length, solver: 'lbfgs' })
      return labelsOnly(outputCode(base, { codeBook: exhaustiveCode(maxK) }).fit({ x, y }))
    },
  },
}

export type DatasetName = 'moons' | 'circles' | 'blobs' | 'xor'

const BLOB_CENTRES = [
  [-1.8, -1],
  [1.8, -1],
  [0, 1.8],
]
const NAMES: Record<DatasetName, string[]> = {
  moons: ['outer moon', 'inner moon'],
  circles: ['outer circle', 'inner circle'],
  blobs: ['blob 1', 'blob 2', 'blob 3'],
  xor: ['same sign', 'opposite signs'],
}

/** The gallery's training data: rows, labels and class names. */
export function makeData(choice: DatasetName, n: number, noise: number): { x: Rows; y: number[]; names: string[] } {
  const path = `data/${choice}/${n}/${noise}`
  if (choice === 'moons' || choice === 'circles') {
    const knobs: Record<string, number> = choice === 'moons' ? { n, noise } : { n, noise, factor: 0.45 }
    const { data } = generate(choice === 'moons' ? moons : circles, { knobs, key: keyFromPath(0, path) })
    return { x: toArray(data.x) as Rows, y: toFlat(data.y), names: NAMES[choice] }
  }
  const g = new Generator(keyFromPath(0, path))
  if (choice === 'blobs') {
    // Three isotropic blobs at fixed centres with standard deviation 3.5 × noise, the rows split evenly.
    const z = g.normal([n, 2], 0, noise * 3.5).data
    const y = Array.from({ length: n }, (_, i) => Math.floor((i * 3) / n))
    const x = y.map((c, i) => [BLOB_CENTRES[c][0] + z[2 * i], BLOB_CENTRES[c][1] + z[2 * i + 1]])
    return { x, y, names: NAMES.blobs }
  }
  // XOR: uniform on [−1, 1]², labelled 1 where the coordinates' signs differ (the noise does not enter).
  const u = g.uniform([n, 2], -1, 1).data
  const x = Array.from({ length: n }, (_, i) => [u[2 * i], u[2 * i + 1]])
  return { x, y: x.map(([a, b]) => (a * b < 0 ? 1 : 0)), names: NAMES.xor }
}

/** A size × size grid over the box, x fastest: the axes and the points in row order. */
export function plane(xr: [number, number], yr: [number, number], size: number) {
  const gx = linspace(xr[0], xr[1], size)
  const gy = linspace(yr[0], yr[1], size)
  const [mx, my] = meshgrid([gx, gy])
  const px = toFlat(mx)
  const py = toFlat(my)
  return { x: toFlat(gx), y: toFlat(gy), points: px.map((v, i) => [v, py[i]]) }
}
