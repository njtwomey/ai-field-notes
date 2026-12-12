/**
 * The two problems of this note's figures, built on the engine: seeded data, the loss as an engine objective, its
 * log₁₀ surface over a (w, b) grid, and the exact optimum from the engine's estimators.
 *
 * - Linear regression with an uncentred feature: the MSE is a quadratic in (w, b) whose valley is long and diagonal.
 * - 1-D logistic regression with an uncentred feature: the cross-entropy valley is longer still, and not quadratic.
 */
import { hessian } from 'omai-engine/autodiff'
import { linearModel } from 'omai-engine/linear'
import { binaryCrossEntropyWithLogits, mse } from 'omai-engine/losses'
import { eigh } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import {
  add,
  item,
  linspace,
  matmul,
  mean,
  mul,
  ones,
  reshape,
  stack,
  tensor,
  toFlat,
  type TensorLike,
  type Value,
} from 'omai-engine/tensor'

export type Vec = [number, number]

/** A loss of θ = (w, b), written with engine operations so it can be differentiated. */
export type Objective = (theta: Value) => Value

/** A loss over (w, b) with the data it was computed on and its log₁₀ surface on a grid. */
export type Surface = {
  /** The data: x and y (y is 0/1 for the logistic problem). */
  x: number[]
  y: number[]
  /** Grid axes and log₁₀ loss, `z[i][j]` at (w[j], b[i]). */
  w: number[]
  b: number[]
  z: number[][]
  /** The exact minimiser (w*, b*) and the loss there. */
  optimum: Vec
  optimumLoss: number
  /** The loss at a point, for the optimisers. */
  f: Objective
}

/** The design [x, 1], n × 2, so that the predictions at θ = (w, b) are design · θ. */
const designOf = (x: Value, n: number) => stack([x, ones([n])], 1)

/**
 * log₁₀ of a loss at every (w[j], b[i]) in one batch: the predictions for all grid points are one n × G product, the
 * loss is taken per entry and averaged over the n examples.
 */
function logGrid(design: Value, w: number[], b: number[], perEntry: (predictions: Value) => Value): number[][] {
  const thetas = tensor([b.flatMap(() => w), b.flatMap((bi) => w.map(() => bi))])
  const losses = toFlat(mean(perEntry(matmul(design, thetas)), 0))
  return b.map((_, i) => losses.slice(i * w.length, (i + 1) * w.length).map((l) => Math.log10(l)))
}

const axis = (lo: number, hi: number, n: number) => toFlat(linspace(lo, hi, n)).map((v) => Math.round(v * 1e4) / 1e4)

/** A seeded generator for one named part of a problem's data. */
const draws = (seed: number, part: string) => new Generator(keyFromPath(0, seed, part))

/** y = 1.5x − 0.5 + noise with x uniform on [0, 4] and noise of standard deviation 0.5; 50 points, seed 0. */
export function regressionSurface(n = 50, seed = 0): Surface {
  const x = draws(seed, 'x').uniform([n], 0, 4)
  const y = add(add(mul(x, 1.5), -0.5), draws(seed, 'noise').normal([n], 0, 0.5))
  const design = designOf(x, n)
  const f: Objective = (theta) => mse(matmul(design, theta), y)
  const fit = linearModel({ family: 'gaussian' }).fit({ x: reshape(x, [n, 1]), y })
  const optimum: Vec = [fit.params.coef[0], fit.params.intercept]
  const w = axis(-1.5, 4.5, 61)
  const b = axis(-5, 4, 61)
  const yColumn = reshape(y, [n, 1])
  return {
    x: toFlat(x),
    y: toFlat(y),
    w,
    b,
    z: logGrid(design, w, b, (p) => mse(p, yColumn, { reduction: 'none' })),
    optimum,
    optimumLoss: item(f(tensor(optimum))),
    f,
  }
}

/** The eigenvalues (λ_min, λ_max) of the Hessian of a quadratic objective, which is the same at every point. */
export function curvature(surface: Surface): { lambdaMin: number; lambdaMax: number } {
  const design = designOf(tensor(surface.x), surface.x.length)
  const y: TensorLike = surface.y
  const H = hessian((theta: Value) => mse(matmul(design, theta), y))(tensor([0, 0]))
  // omai's eigh is ascending.
  const [lambdaMin, lambdaMax] = toFlat(eigh(H).eigenvalues)
  return { lambdaMin, lambdaMax }
}

/** Two unit-variance classes centred at x = 3 (y = 0) and x = 5 (y = 1), labels equally likely; 100 points, seed 0. */
export function logisticSurface(n = 100, seed = 0): Surface {
  const y = tensor(toFlat(draws(seed, 'y').integers(0, 2, [n])))
  const x = add(draws(seed, 'x').normal([n]), add(mul(y, 2), 3))
  const design = designOf(x, n)
  const f: Objective = (theta) => binaryCrossEntropyWithLogits(matmul(design, theta), y)
  const fit = linearModel({ family: 'binomial', alpha: 0 }).fit({ x: reshape(x, [n, 1]), y })
  const optimum: Vec = [fit.params.coef[0], fit.params.intercept]
  const w = axis(-1, 5, 81)
  const b = axis(-20, 4, 81)
  const yColumn = reshape(y, [n, 1])
  return {
    x: toFlat(x),
    y: toFlat(y),
    w,
    b,
    z: logGrid(design, w, b, (z) => binaryCrossEntropyWithLogits(z, yColumn, { reduction: 'none' })),
    optimum,
    optimumLoss: item(f(tensor(optimum))),
    f,
  }
}
