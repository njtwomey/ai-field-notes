/**
 * Stacking studies for the stacking note, on omai: four regression models of different kinds are fitted to one
 * synthetic curve, their out-of-fold predictions come from the engine's `crossValPredict`, and the stacking weights from
 * its non-negative least squares (`nnls`) or unconstrained least squares (`lsqLinear`). Three ways of building the
 * meta-model's training set are compared: in-sample predictions (leaky), one held-out split (blending) and K-fold
 * out-of-fold predictions (stacking).
 */
import { type Estimator, type Fitted, kNeighboursRegressor } from 'omai-engine/learn'
import { crossValPredict, kFold } from 'omai-engine/learn/model-selection'
import { linearModel } from 'omai-engine/linear'
import { lsqLinear, nnls } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { decisionTreeRegressor } from 'omai-engine/trees'

/** The range of the input. */
export const STACK_RANGE: [number, number] = [0, 6]
/** The true curve: a linear trend, a step at x = 3 and a fast wiggle, so that no one model fits all three. */
export const stackTruth = (x: number) => 0.4 * x + (x > 3 ? 1.5 : 0) + 0.6 * Math.sin(4 * x)
/** Grid on which the fitted curves are drawn. */
export const STACK_GRID = Array.from(
  { length: 241 },
  (_, i) => STACK_RANGE[0] + ((STACK_RANGE[1] - STACK_RANGE[0]) * i) / 240,
)

/** The base models, in the order of the weights. */
export const BASE_NAMES = ['linear', '1-nearest neighbour', '8-nearest neighbours', 'tree of depth 2'] as const

function bases(): Estimator[] {
  return [
    linearModel({ family: 'gaussian', alpha: 0 }),
    kNeighboursRegressor({ nNeighbors: 1 }),
    kNeighboursRegressor({ nNeighbors: 8 }),
    decisionTreeRegressor({ maxDepth: 2 }),
  ]
}

/** The three ways of building the meta-model's training set. */
export const SCHEMES = ['in-sample', 'blending', 'out-of-fold'] as const
export type Scheme = (typeof SCHEMES)[number]

export type StackInput = {
  n: number
  noise: number
  folds: number
  holdout: number
  nonNegative: boolean
  seed: number
}

export type StackResult = {
  x: number[]
  y: number[]
  /** weights[scheme][base]. */
  weights: number[][]
  /** Test mean squared error of each base model refitted on all the training rows. */
  baseMse: number[]
  /** Test mean squared error of each scheme's combination of the refitted base models. */
  stackMse: number[]
  /** Each scheme's combined curve on STACK_GRID. */
  curves: number[][]
  /** The best single model's curve on STACK_GRID. */
  bestCurve: number[]
  best: number
}

/** n points from the curve with Gaussian noise of standard deviation `noise`, from a seeded generator. */
export function stackRows(n: number, noise: number, seed: number, part: number): { x: number[]; y: number[] } {
  const g = new Generator(keyFromPath(seed, part))
  const x = Array.from(toFlat(g.uniform([n], STACK_RANGE[0], STACK_RANGE[1])))
  const e = Array.from(toFlat(g.normal([n], 0, noise)))
  return { x, y: x.map((v, i) => stackTruth(v) + e[i]) }
}

const column = (x: readonly number[]) => x.map((v) => [v])
/** A fitted regressor's predictions at the points x. */
function predictRows(f: Fitted, x: readonly number[]): number[] {
  if (f.predict === undefined) throw new Error(`${f.estimator} cannot predict`)
  return Array.from(toFlat(f.predict(column(x))))
}

const mse = (p: readonly number[], y: readonly number[]) => p.reduce((a, v, i) => a + (v - y[i]) ** 2, 0) / y.length

/** Least-squares weights of the columns (no intercept), non-negative or unconstrained. */
export function stackingWeights(
  cols: readonly (readonly number[])[],
  y: readonly number[],
  nonNegative: boolean,
): number[] {
  const a = y.map((_, i) => cols.map((c) => c[i]))
  const fit = nonNegative ? nnls(a, [...y]) : lsqLinear(a, [...y])
  return Array.from(toFlat(fit.x))
}

/** Fit the four bases, build the meta-model's training set three ways, and score each combination on 1000 test rows. */
export function stackingStudy(input: StackInput): StackResult {
  const { n, noise, folds, holdout, nonNegative, seed } = input
  const train = stackRows(n, noise, seed, 1)
  const test = stackRows(1000, noise, seed, 2)
  const data = { x: column(train.x), y: train.y }
  const models = bases()
  const fitted = models.map((m) => m.fit(data))
  const predictOn = (x: readonly number[]) => fitted.map((f) => predictRows(f, x))

  // In-sample: the bases' predictions on the rows they were fitted to.
  const inSample = predictOn(train.x)
  // Out-of-fold: each row predicted by the copy of each base fitted without its fold.
  const outOfFold = models.map((m) =>
    Array.from(toFlat(crossValPredict(m, data, { cv: kFold(folds, { shuffle: true }), key: keyFromPath(seed, 3) }))),
  )
  // Blending: bases fitted on the first part, weights fitted on their predictions for the held-out rest.
  const cut = Math.max(2, Math.round(n * (1 - holdout)))
  const fitPart = { x: column(train.x.slice(0, cut)), y: train.y.slice(0, cut) }
  const held = train.x.slice(cut)
  const blendCols = models.map((m) => predictRows(m.fit(fitPart), held))

  const weights = [
    stackingWeights(inSample, train.y, nonNegative),
    stackingWeights(blendCols, train.y.slice(cut), nonNegative),
    stackingWeights(outOfFold, train.y, nonNegative),
  ]
  const testCols = predictOn(test.x)
  const gridCols = predictOn(STACK_GRID)
  const combine = (cols: number[][], w: number[]) => cols[0].map((_, i) => cols.reduce((a, c, l) => a + w[l] * c[i], 0))
  const baseMse = testCols.map((c) => mse(c, test.y))
  const best = baseMse.indexOf(Math.min(...baseMse))
  return {
    x: train.x,
    y: train.y,
    weights,
    baseMse,
    stackMse: weights.map((w) => mse(combine(testCols, w), test.y)),
    curves: weights.map((w) => combine(gridCols, w)),
    bestCurve: gridCols[best],
    best,
  }
}
