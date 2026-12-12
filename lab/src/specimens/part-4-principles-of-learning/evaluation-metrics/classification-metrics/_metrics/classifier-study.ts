/**
 * The classifier dashboard's fit: one dataset, one classifier with its hyperparameters (all omai-engine estimators;
 * the training procedure is fixed), and everything the page draws that does not depend on the threshold: the scores
 * of the cases, the score field over a grid of the feature plane, the probabilities where the model has them, and the
 * Bayes-optimal scores where the data's generating process is known. Runs in classifier.worker.ts.
 */
import { xy } from 'omai-engine/data'
import { gradientBoostingClassifier, randomForestClassifier } from 'omai-engine/ensembles'
import { gpClassifier } from 'omai-engine/gp'
import { rbfKernel, scaleKernel } from 'omai-engine/kernels'
import {
  gaussianNaiveBayes,
  kNeighboursClassifier,
  linearDiscriminant,
  makePipeline,
  quadraticDiscriminant,
} from 'omai-engine/learn'
import { polynomialFeatures, splineFeatures, standardScaler } from 'omai-engine/learn/preprocessing'
import { linearModel } from 'omai-engine/linear'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { fit, mlp, Tanh } from 'omai-engine/nn'
import { expit, logit } from 'omai-engine/numerics/special'
import { adamw } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { svc } from 'omai-engine/svm'
import { clip, linspace, take, type Tensor, toFlat } from 'omai-engine/tensor'
import { decisionTreeClassifier } from 'omai-engine/trees'
import { classifierData, type DataKnobs, type DatasetKey, type Rows } from './classifier-data'

export type ModelKey =
  | 'logistic'
  | 'polynomial'
  | 'spline'
  | 'knn'
  | 'lda'
  | 'qda'
  | 'bayes'
  | 'svm'
  | 'tree'
  | 'forest'
  | 'boosting'
  | 'gp'
  | 'mlp'

/** A model's hyperparameters (only its own are read). */
export type Hyper = Readonly<
  Partial<
    Record<
      'l2' | 'degree' | 'knots' | 'k' | 'C' | 'gamma' | 'depth' | 'trees' | 'lengthscale' | 'width' | 'decay',
      number
    >
  >
>

export interface ClassifierInput {
  readonly dataset: DatasetKey
  readonly n: number
  readonly prevalence: number
  readonly knobs: DataKnobs
  readonly model: ModelKey
  readonly hyper: Hyper
}

export interface ClassifierStudy {
  readonly x: Rows
  readonly y: number[]
  /** The score scale: the log-odds of class 1, or the SVM's margin. */
  readonly kind: 'log-odds' | 'margin'
  readonly scores: number[]
  /** P(y = 1 | x) of each case, when the model gives probabilities. */
  readonly probability: number[] | null
  readonly gx: number[]
  readonly gy: number[]
  /** The score over the grid, row by row (y outer, x inner). */
  readonly field: number[][]
  readonly bayes: { readonly onGrid: number[][]; readonly scores: number[]; readonly error: number } | null
}

export const GRID = 64

type Scorer = { kind: 'log-odds' | 'margin'; score: (x: Rows) => number[]; probability?: (x: Rows) => number[] }

/** Probabilities are clipped to [ε, 1 − ε] before the logit, so that certain cases (k-NN, trees) stay on the chart. */
const EPS = 1e-3

function fromProbability(p: (x: Rows) => number[]): Scorer {
  return { kind: 'log-odds', probability: p, score: (x) => Array.from(toFlat(logit(clip(p(x), EPS, 1 - EPS)))) }
}

/** A classifier scored by its probability of class 1 (the second column of predictProba). */
const probaScorer = (m: { predictProba?: (x: Rows) => Tensor }) =>
  fromProbability((x) => {
    if (!m.predictProba) throw new Error('the classifier gives no probabilities')
    return Array.from(toFlat(take(m.predictProba(x), [1], 1)))
  })

/** Two tanh hidden layers on standardised inputs, 300 full-batch AdamW epochs on the logistic loss. */
function mlpScorer(x: Rows, y: readonly number[], width: number, decay: number): Scorer {
  const scaler = standardScaler().fit({ x })
  const net = mlp([2, width, width, 1], { activation: () => new Tanh(), key: keyFromPath(0, 'lab/metrics/mlp') })
  fit(
    net,
    xy(
      scaler.transform(x),
      y.map((v) => [v]),
    ),
    {
      loss: (p, t) => binaryCrossEntropyWithLogits(p, t),
      optimizer: adamw({ learningRate: 0.03, weightDecay: decay }),
      epochs: 300,
    },
  )
  return fromProbability((rows) => Array.from(toFlat(expit(net.forward(scaler.transform(rows))))))
}

/** Fit the model; L2 strengths λ on the summed log loss are omai's per-case alpha = λ / n. */
function fitModel(model: ModelKey, h: Hyper, d: { x: Rows; y: number[] }): Scorer {
  const n = d.y.length
  const l2 = h.l2 ?? 1
  switch (model) {
    case 'logistic': {
      const m = linearModel({ family: 'binomial', alpha: l2 / n }).fit(d)
      return fromProbability((x) => Array.from(toFlat(m.predict(x))))
    }
    case 'polynomial': {
      const m = makePipeline(
        standardScaler(),
        polynomialFeatures({ degree: h.degree ?? 3, includeBias: false }),
        linearModel({ family: 'binomial', alpha: l2 / n }),
      ).fit(d)
      return fromProbability((x) => Array.from(toFlat(m.predict!(x))))
    }
    case 'spline': {
      const m = makePipeline(
        splineFeatures({ nKnots: h.knots ?? 6, degree: 3, extrapolation: 'continue', includeBias: false }),
        linearModel({ family: 'binomial', alpha: l2 / n }),
      ).fit(d)
      return fromProbability((x) => Array.from(toFlat(m.predict!(x))))
    }
    case 'knn':
      return probaScorer(kNeighboursClassifier({ nNeighbors: Math.min(h.k ?? 15, n) }).fit(d))
    case 'lda':
      return probaScorer(linearDiscriminant().fit(d))
    case 'qda':
      return probaScorer(quadraticDiscriminant({ regParam: 0.01 }).fit(d))
    case 'bayes':
      return probaScorer(gaussianNaiveBayes().fit(d))
    case 'svm': {
      // k(x, x′) = exp(−γ‖x − x′‖²).
      const m = svc.with({ C: h.C ?? 1, kernel: 'rbf', gamma: h.gamma ?? 1.4 }).fit(d)
      return { kind: 'margin', score: (x) => Array.from(toFlat(m.decisionFunction(x))) }
    }
    case 'tree':
      return probaScorer(decisionTreeClassifier({ maxDepth: h.depth ?? 4 }).fit(d))
    case 'forest':
      return probaScorer(
        randomForestClassifier({ nEstimators: h.trees ?? 50, maxDepth: h.depth ?? 6, maxFeatures: 1 }).fit(d, {
          key: keyFromPath(0, 'lab/metrics/forest'),
        }),
      )
    case 'boosting':
      return probaScorer(
        gradientBoostingClassifier({ nEstimators: h.trees ?? 60, learningRate: 0.2, maxDepth: h.depth ?? 2 }).fit(d),
      )
    case 'gp':
      return probaScorer(
        gpClassifier
          .with({ kernel: scaleKernel(rbfKernel({ lengthScale: h.lengthscale ?? 0.6 }), 4), optimise: false })
          .fit(d),
      )
    case 'mlp':
      return mlpScorer(d.x, d.y, h.width ?? 12, h.decay ?? 1e-4)
  }
}

/** The data, the fitted model's scores on the cases and the plane, and the Bayes-optimal scores. */
export function classifierStudy(input: ClassifierInput): ClassifierStudy {
  const data = classifierData(input.dataset, input.n, input.prevalence, input.knobs)
  const scorer = fitModel(input.model, input.hyper, { x: data.x, y: data.y })
  const span = (a: number): [number, number] => {
    const v = data.x.map((r) => r[a])
    const [lo, hi] = [Math.min(...v), Math.max(...v)]
    const pad = 0.08 * (hi - lo || 1)
    return [lo - pad, hi + pad]
  }
  const [x0, x1] = span(0)
  const [y0, y1] = span(1)
  const gx = Array.from(toFlat(linspace(x0, x1, GRID)))
  const gy = Array.from(toFlat(linspace(y0, y1, GRID)))
  const plane: Rows = gy.flatMap((v) => gx.map((u) => [u, v]))
  const toGrid = (s: readonly number[]) => gy.map((_, i) => s.slice(i * GRID, (i + 1) * GRID))
  const truth = data.truth
  return {
    x: data.x,
    y: data.y,
    kind: scorer.kind,
    scores: scorer.score(data.x),
    probability: scorer.probability ? scorer.probability(data.x) : null,
    gx,
    gy,
    field: toGrid(scorer.score(plane)),
    bayes: truth ? { onGrid: toGrid(truth.score(plane)), scores: truth.score(data.x), error: truth.bayesError } : null,
  }
}
