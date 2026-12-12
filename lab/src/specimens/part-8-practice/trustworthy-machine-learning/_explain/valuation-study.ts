/**
 * The data-valuation specimen's computation (omai-engine/explain), run in `valuation.worker.ts`: two Gaussian blobs
 * with a share of labels flipped (omai's `blobs` and `withLabelNoise`), one L2 logistic regression (omai's
 * `linearModel`, binomial), and five data attributions that rank the training points by how suspect they are:
 * influence on the validation loss and self-influence (`influenceFunctions`), TracIn self-influence over the
 * checkpoints of a gradient-descent run (`tracIn`), KNN-Shapley (`knnShapley`) and truncated Monte Carlo data
 * Shapley (`dataShapleyAlgorithm`).
 */
import { generate, withLabelNoise } from 'omai-engine/data'
import { blobs } from 'omai-engine/datasets'
import {
  dataShapleyAlgorithm,
  influenceFunctions,
  knnShapley,
  shapleyEstimates,
  totalLoss,
  tracIn,
  type ExampleLoss,
} from 'omai-engine/explain'
import type { Scorer } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { auc, rocCurve } from 'omai-engine/metrics'
import { valueAndGrad } from 'omai-engine/autodiff'
import { applyUpdates, sgd } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import {
  add,
  asTensor,
  concat,
  dot,
  mul,
  softplus,
  sum,
  square,
  tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export const METHODS = ['influence', 'self-influence', 'tracin', 'knn-shapley', 'data-shapley'] as const
export type ValuationMethod = (typeof METHODS)[number]

export type ValuationSetup = {
  n: number
  rate: number
  separation: number
  seed: number
  K: number
  permutations: number
  tolerance: number
}
export type ValuationInput = ValuationSetup & { kind: 'valuation' }

/** Two blobs `separation` sd apart on a polygon about the origin, n rows, sd 1. */
const blobData = (s: Pick<ValuationSetup, 'separation' | 'seed'>, n: number, name: string) =>
  generate(blobs, {
    knobs: { n, centers: 2, clusterStd: 1, layout: 'polygon', separation: s.separation },
    key: keyFromPath(s.seed, 'lab/explain/valuation', name),
  })

/** The training data of a setup: rows, observed labels and which labels were flipped. */
export function trainingData(s: Pick<ValuationSetup, 'n' | 'rate' | 'separation' | 'seed'>) {
  const noisy = withLabelNoise(blobData(s, s.n, 'train'), {
    rate: s.rate,
    key: keyFromPath(s.seed, 'lab/explain/valuation', 'flip'),
  })
  const clean = Array.from(toFlat(blobData(s, s.n, 'train').data.y))
  const y = Array.from(toFlat(noisy.data.y))
  return {
    x: toArray(noisy.data.x) as number[][],
    y,
    /** 1 where withLabelNoise changed the label. */
    flipped: y.map((v, i): number => (v === clean[i] ? 0 : 1)),
  }
}

export type ValuationResult = {
  /** The fitted boundary θ₁x₁ + θ₂x₂ + b = 0 as [θ₁, θ₂, b]. */
  theta: [number, number, number]
  /** Validation accuracy of the fit. */
  accuracy: number
  /** Per method, one score per training point: higher is more suspect. */
  suspicion: Record<ValuationMethod, number[]>
  /** Per method, the share of flipped labels found against the share of points inspected, and its AUROC. */
  gain: Record<ValuationMethod, { x: number[]; y: number[]; auroc: number }>
}

/** The per-example log loss of a logistic model with parameters [w₁, w₂, b]: softplus(z) − yz, z = w·x + b. */
const logLoss: ExampleLoss = (p: Value, x: Value, y: number) => {
  const z = dot(p, concat([x, tensor([1])]))
  return add(softplus(z), mul(-y, z))
}

/** Accuracy of a binomial linear model, whose `predict` is P(y = 1): the label is P > ½. */
const ACCURACY: Scorer = {
  name: 'accuracy',
  response: 'predict',
  score: (fitted, data) => {
    const p = fitted.predict ? toFlat(fitted.predict(data.x)) : new Float64Array(0)
    const y = toFlat(asTensor(data.y ?? []))
    let right = 0
    p.forEach((v, i) => {
      if ((v > 0.5 ? 1 : 0) === y[i]) right++
    })
    return right / Math.max(1, p.length)
  },
}

/** The share of positives found among the first k inspected, against k/n, and the AUROC of the ranking. */
function gainOf(flipped: readonly number[], score: readonly number[]) {
  const n = score.length
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => (score[b] ?? 0) - (score[a] ?? 0))
  const total = Math.max(
    1,
    flipped.reduce((a, b) => a + b, 0),
  )
  const x = [0]
  const y = [0]
  let found = 0
  order.forEach((i, k) => {
    found += flipped[i] ?? 0
    x.push((k + 1) / n)
    y.push(found / total)
  })
  const roc = rocCurve(flipped, score)
  return { x, y, auroc: auc(roc.fpr, roc.tpr) }
}

export function valuationStudy(s: ValuationInput, progress?: (f: number) => void): ValuationResult {
  const train = trainingData(s)
  const valid = blobData(s, 200, 'valid')
  const validX = toArray(valid.data.x) as number[][]
  const validY = Array.from(toFlat(valid.data.y))
  const n = train.y.length
  const alpha = 1 / n
  // L2 logistic regression: mean log loss + (α/2)‖w‖², α = 1/n (the total loss plus ½‖w‖²).
  const estimator = linearModel({ family: 'binomial', alpha, solver: 'newton' })
  const fit = estimator.fit({ x: train.x, y: train.y })
  const coef = Array.from(fit.params.coef)
  const theta: [number, number, number] = [coef[0] ?? 0, coef[1] ?? 0, fit.params.intercept]
  const accuracy = ACCURACY.score(fit, { x: validX, y: validY })
  const params = [...theta]
  const trainData = { x: train.x, y: train.y }
  progress?.(0.05)

  // Influence on the validation loss (summed over validation points) and self-influence, with the penalty's Hessian α.
  const onValid = influenceFunctions(logLoss, params, trainData, { x: validX, y: validY }, { damping: alpha })
  const influence = train.y.map((_, i) => onValid.influence.reduce((a, row) => a + (row[i] ?? 0), 0))
  const self = influenceFunctions(logLoss, params, trainData, trainData, { damping: alpha })
  const selfInfluence = train.y.map((_, i) => -(self.influence[i]?.[i] ?? 0))
  progress?.(0.15)

  // TracIn: gradient descent on the same objective from zero, a checkpoint every 10 of 200 steps.
  const objective = (p: Value) =>
    add(mul(1 / n, totalLoss(logLoss, p, trainData)), mul(alpha / 2, sum(square(mul(p, tensor([1, 1, 0]))))))
  const rate = 1
  const opt = sgd({ learningRate: rate })
  let p: Value = tensor([0, 0, 0])
  let state = opt.init(p)
  const checkpoints: { params: number[]; learningRate: number }[] = []
  for (let t = 0; t < 200; t++) {
    if (t % 10 === 0) checkpoints.push({ params: Array.from(toFlat(p)), learningRate: rate * 10 })
    const { grad } = valueAndGrad(objective)(p)
    const u = opt.update(grad, state, p)
    state = u.state
    p = applyUpdates(p, u.updates) as Value
  }
  const traced = tracIn(logLoss, checkpoints, trainData, trainData)
  const tracin = train.y.map((_, i) => traced[i]?.[i] ?? 0)
  progress?.(0.25)

  const knn = knnShapley(train.x, train.y, validX, validY, s.K).map((v) => -v)
  progress?.(0.3)

  // Truncated Monte Carlo data Shapley: one permutation per step, refitting the logistic regression on each prefix.
  const tmc = dataShapleyAlgorithm(
    estimator,
    trainData,
    { x: validX, y: validY },
    {
      nPermutations: s.permutations,
      truncationTolerance: s.tolerance,
      scoring: ACCURACY,
      emptyUtility: 0.5,
      key: keyFromPath(s.seed, 'lab/explain/valuation', 'tmc'),
    },
  )
  let last: unknown = null
  for (const { state: st, t } of iterate(tmc, { maxSteps: s.permutations })) {
    last = st
    progress?.(0.3 + (0.7 * t) / Math.max(1, s.permutations))
  }
  const shapley = last
    ? Array.from(
        shapleyEstimates(last as Parameters<typeof shapleyEstimates>[0]).values,
        (v) => -(Number.isFinite(v) ? v : 0),
      )
    : train.y.map(() => 0)

  const suspicion: Record<ValuationMethod, number[]> = {
    influence,
    'self-influence': selfInfluence,
    tracin,
    'knn-shapley': knn,
    'data-shapley': shapley,
  }
  const gain = Object.fromEntries(METHODS.map((m) => [m, gainOf(train.flipped, suspicion[m])])) as Record<
    ValuationMethod,
    { x: number[]; y: number[]; auroc: number }
  >
  return { theta, accuracy, suspicion, gain }
}
