/**
 * The mixup study of the mixup-and-cutmix note, composed from engine calls: two moons with uniform random angles
 * (`moons`, whose truth carries the exact class posterior), a small training set and a large test set; the same
 * multilayer perceptron (`mlp`) trained twice by `fit` with full-batch Adam, once on the cross-entropy of the plain
 * examples (empirical risk minimisation) and once on mixup batches. A mixup batch draws one λ ~ Beta(α, α) per example
 * (`beta`) and a partner by a permutation of the batch (`permutation`), and trains on λx + (1 − λ)x' with the target
 * λy + (1 − λ)y' (`oneHot`, `crossEntropy` with probability targets). The engine's `withMixup` mixes images only;
 * the stand-in `mixupBatch` here mixes rows of a feature matrix (sketched in OMAI_ENGINE_GAPS.md under training-1).
 */
import { generate, xy } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { fit, mlp } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { beta, foldIn, keyFromPath, permutation, type Key } from 'omai-engine/random'
import { add, mul, oneHot, reshape, softmax, sub, take, tensor, toFlat, type Value } from 'omai-engine/tensor'

export interface MixupInput {
  /** Beta(α, α) concentration of the mixing weight. */
  readonly alpha: number
  readonly epochs: number
  readonly learningRate: number
  readonly nTrain: number
  /** Standard deviation of the noise around the arcs. */
  readonly noise: number
  readonly seed: number
}

export interface MixupFit {
  /** P(class 1) on the grid, rows bottom-up (row i at GRID_Y[i]). */
  readonly grid: number[][]
  readonly accuracy: number
  /** Mean negative log-likelihood of the test labels, in nats. */
  readonly nll: number
  /** Mean top-class probability on the test points. */
  readonly confidence: number
  /** Mean |p − p_Bayes| of P(class 1) on the test points. */
  readonly posteriorGap: number
}

export interface MixupStudy {
  readonly x: number[]
  readonly y: number[]
  readonly label: number[]
  /** A sample of mixed pairs from one mixup batch: the two points, λ and the mixed point. */
  readonly pairs: { a: [number, number]; b: [number, number]; lambda: number; mixed: [number, number] }[]
  readonly bayes: number[][]
  readonly bayesAccuracy: number
  readonly erm: MixupFit
  readonly mixup: MixupFit
}

export const GRID_X = Array.from({ length: 49 }, (_, i) => -1.6 + (4.2 * i) / 48)
export const GRID_Y = Array.from({ length: 33 }, (_, i) => -1.1 + (2.8 * i) / 32)
const N_TEST = 2000
const N_PAIRS = 14

/**
 * One mixup batch of a feature matrix x [n, d] and integer labels y [n]: each row is mixed with the row a permutation
 * assigns it, with weight λ ~ Beta(α, α), and the one-hot targets are mixed with the same weights.
 */
export function mixupBatch(key: Key, x: Value, y: Value, classes: number, alpha: number) {
  const n = x.shape[0] ?? 0
  const lambda = reshape(beta(foldIn(key, 0), [n], alpha, alpha), [n, 1])
  const partner = permutation(foldIn(key, 1), n)
  const xs = add(mul(lambda, x), mul(sub(1, lambda), take(x, partner, 0)))
  const hot = oneHot(y, classes)
  const ys = add(mul(lambda, hot), mul(sub(1, lambda), take(hot, partner, 0)))
  return { x: xs, y: ys, lambda, partner }
}

export function mixupStudy(input: MixupInput, progress: (f: number) => void = () => {}): MixupStudy {
  const root = keyFromPath(0, 4200, input.seed)
  const sample = (n: number, part: number) =>
    generate(moons, { knobs: { n, noise: input.noise, spacing: 'random' }, key: foldIn(root, part) })
  const trainSet = sample(input.nTrain, 0)
  const testSet = sample(N_TEST, 1)
  const train = trainSet.data
  const posterior = trainSet.truth.posterior
  if (!posterior) throw new Error('moons: no posterior')

  const points = tensor(GRID_Y.flatMap((gy) => GRID_X.map((gx) => [gx, gy])))
  const toGrid = (flat: ArrayLike<number | bigint>) =>
    GRID_Y.map((_, i) => GRID_X.map((_, j) => Number(flat[(i * GRID_X.length + j) * 2 + 1])))
  const bayes = toGrid(toFlat(posterior(points)))
  const testLabels = Array.from(toFlat(testSet.data.y), Number)
  const testBayes = toFlat(posterior(testSet.data.x))
  let bayesHits = 0
  for (let i = 0; i < testLabels.length; i++) {
    const p1 = Number(testBayes[i * 2 + 1])
    if ((p1 > 0.5 ? 1 : 0) === testLabels[i]) bayesHits++
  }

  const run = (alpha: number, part: number): MixupFit => {
    const model = mlp([2, 64, 64, 2], { key: foldIn(root, 10) })
    fit(model, xy(train.x, train.y), {
      objective: (params, batch, scope) => {
        const x = batch.x as Value
        const y = batch.y as Value
        if (alpha <= 0) return crossEntropy(scope.apply(params, x), y)
        const mixed = mixupBatch(scope.key, x, y, 2, alpha)
        return crossEntropy(scope.apply(params, mixed.x), mixed.y)
      },
      optimizer: adam({ learningRate: input.learningRate }),
      epochs: input.epochs,
      key: foldIn(root, 20 + part),
    })
    const grid = toGrid(toFlat(softmax(model.forward(points) as Value, -1)))
    const p = toFlat(softmax(model.forward(testSet.data.x) as Value, -1))
    let hits = 0
    let nll = 0
    let confidence = 0
    let gap = 0
    for (let i = 0; i < testLabels.length; i++) {
      const p1 = Number(p[i * 2 + 1])
      const label = testLabels[i] ?? 0
      if ((p1 > 0.5 ? 1 : 0) === label) hits++
      nll -= Math.log(Math.max(label === 1 ? p1 : 1 - p1, 1e-300))
      confidence += Math.max(p1, 1 - p1)
      gap += Math.abs(p1 - Number(testBayes[i * 2 + 1]))
    }
    const m = testLabels.length
    return { grid, accuracy: hits / m, nll: nll / m, confidence: confidence / m, posteriorGap: gap / m }
  }

  const erm = run(0, 0)
  progress(0.5)
  const mixup = run(input.alpha, 1)
  progress(1)

  // One mixup batch with the same α, for drawing: the first few examples and their partners.
  const xs = Array.from(toFlat(train.x), Number)
  const shown = mixupBatch(foldIn(root, 30), train.x, train.y, 2, input.alpha)
  const lam = Array.from(toFlat(shown.lambda), Number)
  const partner = Array.from(toFlat(shown.partner), Number)
  const mixedX = Array.from(toFlat(shown.x), Number)
  const pairs = Array.from({ length: Math.min(N_PAIRS, input.nTrain) }, (_, i) => {
    const j = partner[i] ?? 0
    return {
      a: [xs[2 * i] ?? 0, xs[2 * i + 1] ?? 0] as [number, number],
      b: [xs[2 * j] ?? 0, xs[2 * j + 1] ?? 0] as [number, number],
      lambda: lam[i] ?? 1,
      mixed: [mixedX[2 * i] ?? 0, mixedX[2 * i + 1] ?? 0] as [number, number],
    }
  })

  return {
    x: xs.filter((_, k) => k % 2 === 0),
    y: xs.filter((_, k) => k % 2 === 1),
    label: Array.from(toFlat(train.y), Number),
    pairs,
    bayes,
    bayesAccuracy: bayesHits / testLabels.length,
    erm,
    mixup,
  }
}
