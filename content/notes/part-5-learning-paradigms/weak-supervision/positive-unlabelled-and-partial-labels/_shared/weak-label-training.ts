/**
 * Training runs for the figures of the positive-unlabelled and partial-label notes, composed from omai-engine calls: a
 * small `mlp` used through `functional`, full-batch Adam steps (`adam`, `applyUpdates`) on the gradient
 * (`valueAndGrad`) of a weak-label risk, and linear softmax models fitted by `lbfgs`. Data come from the engine's
 * `positiveUnlabelled` and `clusterAssumption` generators.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { clusterAssumption, positiveUnlabelled } from 'omai-engine/datasets'
import { functional, mlp, ReLU, type Params } from 'omai-engine/nn'
import { adam, applyUpdates, lbfgs } from 'omai-engine/optim'
import { keyFromPath, type Key } from 'omai-engine/random'
import {
  add,
  argmax,
  logSoftmax,
  matmul,
  mean,
  minimum,
  mul,
  reshape,
  slice,
  softmax,
  softplus,
  neg,
  square,
  sum,
  tensor,
  toArray,
  toFlat,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'
import { puRisk } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import {
  candidateSets,
  clplLoss,
  complementaryLabels,
  complementaryRisk,
  type DistractorMode,
  matrixOf,
  naivePartialLoss,
  prodenLoss,
  prodenWeights,
  similarPairs,
  similarUnlabelledRisk,
} from './weak-label-risks'

/** A network as init and apply on explicit parameters. */
interface Network {
  init(key: Key): Params
  apply(p: Params, x: Value): Value
}

/** A ReLU network with the given widths (input first, outputs last). */
function network(widths: number[]): Network {
  const net = functional(mlp(widths, { activation: () => new ReLU() }))
  return { init: (key) => net.init(key), apply: (p, x) => net.apply(p, x) }
}

/** Full-batch Adam on an objective of the parameters; calls `record` before every step and after the last. */
function adamRun(
  start: Params,
  steps: number,
  rate: number,
  objective: (p: Params, step: number) => Value,
  record: (p: Params, step: number) => void,
): Params {
  const rule = adam({ learningRate: rate })
  let params = start
  let opt = rule.init(params)
  for (let t = 0; t < steps; t++) {
    record(params, t)
    const { grad } = valueAndGrad((p: Params) => objective(p, t))(params)
    const { updates, state } = rule.update(grad, opt, params)
    params = applyUpdates(params, updates) as Params
    opt = state
  }
  record(params, steps)
  return params
}

// ---------------------------------------------------------------------------------------------------------------------
// Unbiased and non-negative PU risk with a flexible model

/** The input of {@link puTraining}. */
export interface PuTrainingInput {
  /** Class prior π of the positives. */
  readonly prior: number
  /** Labelled positives n_p and unlabelled points n_u. */
  readonly positives: number
  readonly unlabelled: number
  /** Input dimension and the distance between the class means. */
  readonly features: number
  readonly separation: number
  /** Hidden width of the two-layer ReLU network. */
  readonly hidden: number
  readonly steps: number
  readonly rate: number
  readonly seed: number
}

/** One training curve per method, recorded every step. */
export interface PuCurves {
  /** The empirical negative-class risk r = R̂_u⁻ − π R̂_p⁻ on the training data. */
  readonly negativeRisk: number[]
  /** The training objective's risk estimate (uPU unbiased; nnPU clipped). */
  readonly risk: number[]
  /** Zero-one error on a fresh fully labelled test set. */
  readonly testError: number[]
}

/** The result of {@link puTraining}. */
export interface PuTrainingResult {
  readonly upu: PuCurves
  readonly nnpu: PuCurves
  /** Test error of the same network trained with unlabelled points as negatives (logistic loss). */
  readonly naive: number[]
}

/**
 * Case-control PU data from the engine's `positiveUnlabelled` generator: the labelled rows of one draw are the
 * positives (SCAR, so they follow p(x | y = 1)), the rows of a second draw are the unlabelled sample from p(x), and a
 * third draw with its true labels is the test set.
 */
export function puData(input: PuTrainingInput) {
  const knobs = (n: number, c: number) => ({
    n,
    features: input.features,
    prior: input.prior,
    labelFrequency: c,
    separation: input.separation,
    mechanism: 'SCAR',
  })
  // Enough rows that the labelled ones number at least n_p, at label frequency 1/2.
  const pool = generate(positiveUnlabelled, {
    knobs: knobs(Math.ceil((4 * input.positives) / input.prior) + 20, 0.5),
    key: keyFromPath(11, input.seed, 0),
  })
  const poolX = toArray(pool.data.x) as number[][]
  const s = toFlat(pool.data.y)
  const positives = poolX.filter((_, i) => s[i] === 1).slice(0, input.positives)
  const unlabelled = toArray(
    generate(positiveUnlabelled, { knobs: knobs(input.unlabelled, 0.5), key: keyFromPath(11, input.seed, 1) }).data.x,
  ) as number[][]
  const test = generate(positiveUnlabelled, { knobs: knobs(1000, 0.5), key: keyFromPath(11, input.seed, 2) })
  const testY = Array.from(toFlat((test.truth.latents as { trueLabels: Tensor }).trueLabels))
  return { positives, unlabelled, testX: test.data.x, testY }
}

/**
 * uPU, nnPU (Kiryo et al. 2017, Algorithm 1 with β = 0 and γ = 1, full batch) and the naive PN fit on the same data,
 * from the same initial network, with the sigmoid loss for the PU risks.
 */
export function puTraining(input: PuTrainingInput, progress: (fraction: number) => void = () => {}): PuTrainingResult {
  const { positives, unlabelled, testX, testY } = puData(input)
  const nP = positives.length
  const x = matrixOf([...positives, ...unlabelled].flat(), nP + unlabelled.length, input.features)
  const labelled = [...positives.map(() => 1), ...unlabelled.map(() => 0)]
  const net = network([input.features, input.hidden, input.hidden, 1])
  const start = net.init(keyFromPath(12, input.seed))
  const scores = (p: Params, z: Value) => reshape(net.apply(p, z), [-1])
  const errorOf = (p: Params) => {
    const f = toFlat(scores(p, testX))
    let wrong = 0
    f.forEach((v, i) => (wrong += (v > 0 ? 1 : 0) === testY[i] ? 0 : 1))
    return wrong / testY.length
  }
  const run = (nonNegative: boolean): PuCurves => {
    const curves: PuCurves = { negativeRisk: [], risk: [], testError: [] }
    let negative = 0
    adamRun(
      start,
      input.steps,
      input.rate,
      (p) => {
        const r = puRisk(scores(p, x), labelled, input.prior, { loss: 'sigmoid' })
        // nnPU: when the negative-class estimate is below zero, ascend it instead of descending the risk.
        return nonNegative && negative < 0 ? neg(r.negativeRisk) : r.risk
      },
      (p) => {
        const r = puRisk(scores(p, x), labelled, input.prior, { loss: 'sigmoid', nonNegative })
        negative = toFlat(r.negativeRisk)[0]
        curves.negativeRisk.push(negative)
        curves.risk.push(toFlat(r.risk)[0])
        curves.testError.push(errorOf(p))
      },
    )
    return curves
  }
  const upu = run(false)
  progress(0.4)
  const nnpu = run(true)
  progress(0.8)
  const naive: number[] = []
  const target = matrixOf(labelled, labelled.length, 1)
  adamRun(
    start,
    input.steps,
    input.rate,
    (p) => {
      const f = net.apply(p, x)
      // Logistic loss with unlabelled points as negatives.
      return mean(add(mul(softplus(neg(f)), target), mul(softplus(f), add(mul(target, -1), 1))))
    },
    (p) => naive.push(errorOf(p)),
  )
  progress(1)
  return { upu, nnpu, naive }
}

// ---------------------------------------------------------------------------------------------------------------------
// Complementary labels with a flexible model

/** The input of {@link complementaryTraining}. */
export interface ComplementaryInput {
  /** Classes K: Gaussian clusters on a ring, one class each. */
  readonly classes: number
  /** Training points per class on average. */
  readonly perClass: number
  /** Standard deviation of each cluster (the ring has radius 3). */
  readonly spread: number
  readonly hidden: number
  readonly steps: number
  readonly rate: number
  readonly seed: number
}

/** The curves of one training run. */
export interface ComplementaryCurves {
  /** Accuracy on a fresh test set. */
  readonly testAccuracy: number[]
  /** The unbiased complementary-label risk R̂ on the training set, whatever the run was trained on. */
  readonly risk: number[]
}

/** The result of {@link complementaryTraining}. */
export interface ComplementaryResult {
  readonly ordinary: ComplementaryCurves
  readonly unbiased: ComplementaryCurves
  /** The gradient-ascent correction (Ishida et al. 2019, Algorithm 1 with β = 0 and γ = 1). */
  readonly ascent: ComplementaryCurves
  /** The share of training rows whose complementary label differs from the true one (always 1). */
  readonly check: number
}

/** Clusters on a ring from the engine's `clusterAssumption` generator, one class per cluster. */
function ringData(classes: number, n: number, spread: number, key: Key) {
  const g = generate(clusterAssumption, { knobs: { n, clusters: classes, classes, spread, purity: 1 }, key })
  return { x: g.data.x, y: Array.from(toFlat(g.data.y)) }
}

/**
 * The same ReLU network trained three ways on one training set: with ordinary labels (cross-entropy), and with one
 * uniform complementary label per row by the unbiased risk of Ishida et al. (2019), and by its gradient-ascent
 * correction: when a per-class term R̂_k is negative, the step ascends the sum of the
 * negative terms instead of descending the risk.
 */
export function complementaryTraining(
  input: ComplementaryInput,
  progress: (fraction: number) => void = () => {},
): ComplementaryResult {
  const K = input.classes
  const train = ringData(K, K * input.perClass, input.spread, keyFromPath(21, input.seed, 0))
  const test = ringData(K, 1000, input.spread, keyFromPath(21, input.seed, 1))
  const bar = complementaryLabels(train.y, K, keyFromPath(21, input.seed, 2))
  const n = train.y.length
  const onehot = new Float64Array(n * K)
  train.y.forEach((c, i) => (onehot[i * K + c] = 1))
  const target = matrixOf(onehot, n, K)
  const net = network([2, input.hidden, input.hidden, K])
  const start = net.init(keyFromPath(22, input.seed))
  const accuracy = (p: Params) => {
    const predicted = toFlat(argmax(net.apply(p, test.x), 1))
    let right = 0
    predicted.forEach((c, i) => (right += c === test.y[i] ? 1 : 0))
    return right / test.y.length
  }
  const crossEntropy = (logits: Value) => mean(neg(sum(mul(target, logSoftmaxOf(logits)), 1)))
  const run = (kind: 'ordinary' | 'none' | 'ascent'): ComplementaryCurves => {
    const curves: ComplementaryCurves = { testAccuracy: [], risk: [] }
    let lowest = 0
    adamRun(
      start,
      input.steps,
      input.rate,
      (p) => {
        const logits = net.apply(p, train.x)
        if (kind === 'ordinary') return crossEntropy(logits)
        if (kind === 'ascent' && lowest < 0) return neg(sum(minimum(complementaryRisk(logits, bar, K).perClass, 0)))
        return complementaryRisk(logits, bar, K).risk
      },
      (p) => {
        const r = complementaryRisk(net.apply(p, train.x), bar, K)
        lowest = Math.min(...toFlat(r.perClass))
        curves.testAccuracy.push(accuracy(p))
        curves.risk.push(toFlat(r.risk)[0])
      },
    )
    return curves
  }
  const ordinary = run('ordinary')
  progress(1 / 3)
  const unbiased = run('none')
  progress(2 / 3)
  const ascent = run('ascent')
  progress(1)
  return { ordinary, unbiased, ascent, check: bar.filter((b, i) => b !== train.y[i]).length / n }
}

/** log softmax over the classes of a [n, K] matrix of logits. */
function logSoftmaxOf(logits: Value): Value {
  return logSoftmax(logits, 1)
}

// ---------------------------------------------------------------------------------------------------------------------
// Partial labels: accuracy against the ambiguity degree

/** The input of {@link partialLabelSweep}. */
export interface PartialLabelInput {
  readonly classes: number
  readonly perClass: number
  readonly spread: number
  readonly mode: DistractorMode
  /** The ambiguity degrees q to fit at. */
  readonly grid: readonly number[]
  readonly seed: number
}

/** Test accuracy of each method at every q of the grid, and the mean candidate-set size. */
export interface PartialLabelResult {
  readonly naive: number[]
  readonly clpl: number[]
  readonly proden: number[]
  readonly setSize: number[]
}

/** A linear softmax model's scores X W + b for a flat parameter vector [W (2 × K) row-major, b (K)]. */
function linearScores(theta: Value, x: Tensor, classes: number): Value {
  const w = reshape(slice(theta, [0], [2 * classes]), [2, classes])
  const b = slice(theta, [2 * classes], [3 * classes])
  return add(matmul(x, w), b)
}

/**
 * Linear softmax models fitted by L-BFGS to candidate sets of every ambiguity degree q on one ring data set: the naive
 * loss that treats every candidate as a positive, CLPL, and PRODEN (ten rounds of re-weighting, each refitted from
 * the last). A small L2 penalty (0.001) keeps the fits bounded when the sets are separable.
 */
export function partialLabelSweep(
  input: PartialLabelInput,
  progress: (fraction: number) => void = () => {},
): PartialLabelResult {
  const K = input.classes
  const train = ringData(K, K * input.perClass, input.spread, keyFromPath(31, input.seed, 0))
  const test = ringData(K, 1500, input.spread, keyFromPath(31, input.seed, 1))
  const n = train.y.length
  const penalty = (theta: Value) => mul(sum(square(theta)), 0.001)
  const start = new Array<number>(3 * K).fill(0)
  const fit = (objective: (s: Value) => Value, from: number[] = start) =>
    Array.from(
      toFlat(
        lbfgs((theta: Value) => add(objective(linearScores(theta, train.x, K)), penalty(theta)), from, {
          maxIterations: 200,
        }).x as Value,
      ),
    )
  const accuracy = (theta: number[]) => {
    const predicted = toFlat(argmax(linearScores(tensor(theta), test.x, K), 1))
    let right = 0
    predicted.forEach((c, i) => (right += c === test.y[i] ? 1 : 0))
    return right / test.y.length
  }
  const out: PartialLabelResult = { naive: [], clpl: [], proden: [], setSize: [] }
  input.grid.forEach((q, j) => {
    const maskValues = candidateSets(train.y, K, q, input.mode, keyFromPath(31, input.seed, 2))
    const mask = matrixOf(maskValues, n, K)
    out.setSize.push(maskValues.reduce((s, v) => s + v, 0) / n)
    out.naive.push(accuracy(fit((s) => naivePartialLoss(s, mask))))
    out.clpl.push(accuracy(fit((s) => clplLoss(s, mask))))
    let theta = start
    let weights = prodenWeights(new Float64Array(n * K).fill(1), maskValues, K)
    for (let round = 0; round < 10; round++) {
      const w = weights
      theta = fit((s) => prodenLoss(s, w), theta)
      weights = prodenWeights(toFlat(softmax(linearScores(tensor(theta), train.x, K), 1)), maskValues, K)
    }
    out.proden.push(accuracy(theta))
    progress((j + 1) / input.grid.length)
  })
  return out
}

// ---------------------------------------------------------------------------------------------------------------------
// Similar and unlabelled pairs

/** The input of {@link suData}. */
export interface SuInput {
  /** The true class prior π of the positive class. */
  readonly prior: number
  /** Similar pairs n_S and unlabelled points n_U. */
  readonly pairs: number
  readonly unlabelled: number
  /** The distance between the two class means. */
  readonly separation: number
  readonly seed: number
}

/**
 * Two Gaussian classes in the plane from the engine's `positiveUnlabelled` generator (its true labels only): a pool
 * from which similar pairs are drawn, an unlabelled sample and a labelled test sample.
 */
export function suData(input: SuInput) {
  const draw = (n: number, part: number) => {
    const g = generate(positiveUnlabelled, {
      knobs: { n, features: 2, prior: input.prior, labelFrequency: 0.5, separation: input.separation },
      key: keyFromPath(41, input.seed, part),
    })
    return {
      x: toArray(g.data.x) as number[][],
      y: Array.from(toFlat((g.truth.latents as { trueLabels: Tensor }).trueLabels)),
    }
  }
  const pool = draw(Math.max(200, 4 * input.pairs), 0)
  const pairs = similarPairs(pool.y, input.prior, input.pairs, keyFromPath(41, input.seed, 3))
  return { pool, pairs, unlabelled: draw(input.unlabelled, 1), test: draw(1000, 2) }
}

/** A fitted linear score f(x) = w·x + b. */
export interface LinearScore {
  readonly w: [number, number]
  readonly b: number
}

/** The linear SU fit for an assumed prior: L-BFGS on the SU risk with the logistic loss plus an L2 penalty λ‖w‖². */
export function suFit(
  data: ReturnType<typeof suData>,
  assumedPrior: number,
  l2 = 0.01,
): LinearScore & { risk: number } {
  const pairX = matrixOf(
    [...data.pairs.first, ...data.pairs.second].flatMap((i) => data.pool.x[i]),
    2 * data.pairs.first.length,
    2,
  )
  const ux = matrixOf(data.unlabelled.x.flat(), data.unlabelled.x.length, 2)
  const score = (theta: Value, x: Tensor) =>
    add(matmul(x, reshape(slice(theta, [0], [2]), [2, 1])), slice(theta, [2], [3]))
  const objective = (theta: Value) =>
    add(
      similarUnlabelledRisk(reshape(score(theta, pairX), [-1]), reshape(score(theta, ux), [-1]), assumedPrior).risk,
      mul(sum(square(slice(theta, [0], [2]))), l2),
    )
  const r = lbfgs(objective, [0, 0, 0], { maxIterations: 200 })
  const [w0, w1, b] = toFlat(r.x as Value)
  return { w: [w0, w1], b, risk: r.fun }
}

/** Accuracy of a linear score on labelled points, predicting the positive class where f(x) > 0. */
export function linearAccuracy(f: LinearScore, x: number[][], y: number[]): number {
  let right = 0
  x.forEach((row, i) => (right += (f.w[0] * row[0] + f.w[1] * row[1] + f.b > 0 ? 1 : 0) === y[i] ? 1 : 0))
  return right / y.length
}

/** Logistic regression (the engine's `linearModel`, binomial family) on the unlabelled sample with its hidden labels. */
export function supervisedFit(data: ReturnType<typeof suData>): LinearScore {
  const fitted = linearModel({ family: 'binomial' }).fit({ x: data.unlabelled.x, y: data.unlabelled.y })
  const p = fitted.params as { coef: number[]; intercept: number }
  return { w: [p.coef[0], p.coef[1]], b: p.intercept }
}

/** The assumed priors of the SU sweep: 0.05 to 0.95 without 1/2, where the SU risk is undefined. */
export const ASSUMED_PRIORS = [
  0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.48, 0.52, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95,
]

/** Test accuracy of the SU fit at every assumed prior of {@link ASSUMED_PRIORS}. */
export function suSweep(data: ReturnType<typeof suData>): number[] {
  return ASSUMED_PRIORS.map((p) => linearAccuracy(suFit(data, p), data.test.x, data.test.y))
}
