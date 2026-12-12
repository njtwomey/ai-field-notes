/**
 * The supervision-map study of the weak-supervision-and-semi-supervised-learning note, composed from omai-engine calls:
 * two moons (`moons`), self-training (`selfTrainingAlgorithm`) from a few exact labels with a small tanh network
 * (`mlpClassifier`) as its base, and the same network fitted to every label after symmetric flips and to the clean
 * labels. Each round reports where its labels sit on the map (the share of points that carry a label, and the share of
 * those labels that are right) and how well the model fitted to them does on fresh points.
 */
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { type Estimator, mlpClassifier, selfTrainingAlgorithm } from 'omai-engine/learn'
import { accuracyScore } from 'omai-engine/metrics'
import { keyFromPath, permutation, uniform } from 'omai-engine/random'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** Training points, fresh test points, the most self-training rounds and the moons' noise. */
const N = 300
const TEST = 1000
const ROUNDS = 12
const NOISE = 0.12

/** The grid on which each model's probability of class 1 is drawn. */
export const X_RANGE: [number, number] = [-1.5, 2.5]
export const Y_RANGE: [number, number] = [-1, 1.5]
export const NX = 41
export const NY = 31
export const GX = toFlat(linspace(X_RANGE[0], X_RANGE[1], NX))
export const GY = toFlat(linspace(Y_RANGE[0], Y_RANGE[1], NY))
const GRID = GY.flatMap((v) => GX.map((u) => [u, v]))

/** The settings of one study. */
export interface SupervisionMapInput {
  /** Exact labels per class at the start of self-training. */
  readonly perClass: number
  /** The confidence a pseudo-label must exceed. */
  readonly tau: number
  /** The probability that each label of the noisy-label baseline is flipped. */
  readonly eta: number
  readonly seed: number
}

/** Where a set of training labels sits on the map, and what a model fitted to them achieves. */
export interface LabelledSet {
  /** The label of each training point, -1 when it has none. */
  readonly labels: number[]
  /** The share of training points that carry a label. */
  readonly coverage: number
  /** The share of those labels that equal the true class. */
  readonly labelAccuracy: number
  /** Accuracy on the fresh test points of the network fitted to these labels. */
  readonly testAccuracy: number
  /** P(class 1) − ½ of that network on the grid, row-major with row 0 at the bottom. */
  readonly field: number[][]
}

export interface SupervisionMapResult {
  readonly tag: string
  readonly x1: number[]
  readonly x2: number[]
  readonly truth: number[]
  /** The training points that carry an exact label at the start. */
  readonly given: number[]
  /** Self-training, round 0 (the given labels alone) to its last round. */
  readonly rounds: LabelledSet[]
  /** Every training point labelled, each label flipped with probability eta. */
  readonly noisy: LabelledSet
  /** Every training point with its true label. */
  readonly clean: LabelledSet
}

/** The base learner: one hidden layer of ten tanh units, fitted by L-BFGS with a light L2 penalty. */
const network = (): Estimator =>
  mlpClassifier({ hidden: [10], activation: 'tanh', solver: 'lbfgs', epochs: 150, alpha: 1e-2 })

function moonsSample(n: number, seed: number, part: number) {
  const d = generate(moons, { knobs: { n, noise: NOISE, spacing: 'random' }, key: keyFromPath(seed, part) }).data
  return { x: toArray(d.x) as number[][], y: Array.from(toFlat(d.y)) }
}

/** Accuracy of a fitted network's predictions against the truth. */
const accuracy = (truth: number[], predicted: ArrayLike<number>) =>
  accuracyScore(truth, Array.from(predicted)).estimate.value

/** P(class 1) − ½ on the grid, as heatmap rows. */
function fieldOf(proba: ArrayLike<number>): number[][] {
  return Array.from({ length: NY }, (_, r) =>
    Array.from({ length: NX }, (_, c) => (proba[2 * (r * NX + c) + 1] ?? 0.5) - 0.5),
  )
}

/** Coverage and label accuracy of a labelling, and the test accuracy and grid of a network fitted to it. */
function describe(
  labels: number[],
  truth: number[],
  fitted: ReturnType<Estimator['revive']>,
  test: { x: number[][]; y: number[] },
): LabelledSet {
  const carried = labels.flatMap((v, i) => (v >= 0 ? [i] : []))
  const right = carried.filter((i) => labels[i] === truth[i]).length
  const predict = fitted.predict
  const proba = fitted.predictProba
  return {
    labels,
    coverage: carried.length / labels.length,
    labelAccuracy: carried.length > 0 ? right / carried.length : Number.NaN,
    testAccuracy: predict ? accuracy(test.y, toFlat(predict(test.x))) : Number.NaN,
    field: proba ? fieldOf(toFlat(proba(GRID))) : [],
  }
}

/**
 * Self-training from `perClass` exact labels per class, the noisy-label baseline at flip rate `eta` and the clean
 * baseline, on one draw of two moons (300 training points, 1000 test points, noise 0.12).
 */
export function supervisionMap(input: SupervisionMapInput, tag = ''): SupervisionMapResult {
  const { perClass, tau, eta, seed } = input
  const train = moonsSample(N, seed, 1)
  const test = moonsSample(TEST, seed, 2)
  // The first perClass points of each class in a random order carry an exact label.
  const order = Array.from(toFlat(permutation(keyFromPath(seed, 3), N)))
  const partial = train.y.map(() => -1)
  const count = [0, 0]
  for (const i of order) {
    const c = train.y[i]
    if (count[c] < perClass) {
      partial[i] = c
      count[c] += 1
    }
  }
  const given = partial.flatMap((v, i) => (v >= 0 ? [i] : []))
  const base = network()

  const algorithm = selfTrainingAlgorithm(
    { x: train.x, y: partial },
    { base, criterion: 'threshold', threshold: tau, kBest: 10, maxIter: ROUNDS },
  )
  const rounds: LabelledSet[] = []
  for (const { state } of iterate(algorithm, { maxSteps: ROUNDS + 1, seed })) {
    rounds.push(describe([...state.labels], train.y, base.revive(state.model), test))
  }

  const flip = toFlat(uniform(keyFromPath(seed, 5), [N]))
  const noisyLabels = train.y.map((c, i) => ((flip[i] ?? 1) < eta ? 1 - c : c))
  const noisy = describe(
    noisyLabels,
    train.y,
    base.fit({ x: train.x, y: noisyLabels }, { key: keyFromPath(seed, 6) }),
    test,
  )
  const clean = describe(
    [...train.y],
    train.y,
    base.fit({ x: train.x, y: train.y }, { key: keyFromPath(seed, 6) }),
    test,
  )

  return {
    tag,
    x1: train.x.map((r) => r[0]),
    x2: train.x.map((r) => r[1]),
    truth: train.y,
    given,
    rounds,
    noisy,
    clean,
  }
}
