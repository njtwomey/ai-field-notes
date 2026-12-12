/**
 * Figure-specific code for the mean map and inverse calibration note, composed from omai-engine calls: bags from the
 * engine's `labelProportionBags` generator, the mean map (bag means inverted by `lstsq`, then a logistic fit to the
 * estimated mean operator by `lbfgs`), inverse calibration (a linear support vector regression on bag means), the
 * proportion loss (`labelProportionClassifier`) and the oracle logistic regression (`linearModel`) on the same bags.
 */
import { generate } from 'omai-engine/data'
import { labelProportionBags } from 'omai-engine/datasets'
import { labelProportionClassifier, bagData } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { accuracyScore, logLoss } from 'omai-engine/metrics'
import { lstsq } from 'omai-engine/numerics/linalg'
import { lbfgs } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import {
  add,
  dot,
  matmul,
  mean,
  mul,
  relu,
  softplus,
  square,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  abs,
  type Value,
} from 'omai-engine/tensor'

/** How rows are grouped into bags: at random, or by sorting on the first feature. */
export type Grouping = 'random' | 'sorted'

/** Rows in bags: features `x` [n][2], hidden labels `y` in {0, 1}, the bag of each row, each bag's fraction of class 1. */
export type Bags = { x: number[][]; y: number[]; bag: number[]; pi: number[]; sizes: number[] }

/** Weights (w₁, w₂, b) of a linear score f(x) = w₁x₁ + w₂x₂ + b; class 1 when f > 0. */
export type Weights = [number, number, number]

/** Two Gaussian classes in the plane (class 0 centred at (s, 0), class 1 at (0, s)) grouped into bags. */
export function proportionBags(n: number, bagSize: number, grouping: Grouping, separation: number, seed: number): Bags {
  const g = generate(labelProportionBags, {
    knobs: { n, bagSize, grouping, separation, classes: 2, features: 2 },
    key: keyFromPath(31, seed),
  })
  const x = toArray(g.data.x) as number[][]
  const y = toFlat(g.truth.latents?.['trueLabels'] as Value)
  const extra = g.truth.extra as { bags: number[]; proportions: number[][]; bagSizes: number[] }
  return { x, y, bag: extra.bags, pi: extra.proportions.map((p) => p[1]), sizes: extra.bagSizes }
}

/** The mean of each bag's rows, with a trailing 1 for the bias: [K][3]. */
export function bagMeans(d: Bags): number[][] {
  const m = d.pi.map(() => [0, 0, 1])
  d.x.forEach((row, i) => {
    const k = d.bag[i]
    m[k][0] += row[0] / d.sizes[k]
    m[k][1] += row[1] / d.sizes[k]
  })
  return m
}

/** The mean of each class's rows [2][2] (the truth the mean map estimates). */
export function classMeans(d: Bags): number[][] {
  const s = [
    [0, 0, 0],
    [0, 0, 0],
  ]
  d.x.forEach((row, i) => {
    s[d.y[i]][0] += row[0]
    s[d.y[i]][1] += row[1]
    s[d.y[i]][2] += 1
  })
  return s.map(([a, b, c]) => [a / Math.max(1, c), b / Math.max(1, c)])
}

const design = (x: number[][]) => tensor(x.map(([a, b]) => [a, b, 1]))

/**
 * The binary mean map (Quadrianto et al. 2009) with labels ±1 and features (x₁, x₂, 1). Bag means are mixtures of the
 * class means, b_k = π_k m₊ + (1 − π_k) m₋; least squares over the K bags estimates m₊ and m₋, and the mean operator is
 * μ = p m₊ − (1 − p) m₋ with p the overall share of class 1. The logistic negative log-likelihood depends on the labels
 * only through μ: (1/n) Σ_i [softplus(θ·x_i) − θ·x_i/2] − θ·μ/2, minimised with an L2 penalty λ|w|² by L-BFGS.
 */
export function meanMap(
  d: Bags,
  l2: number,
  meanOperator?: number[],
): { weights: Weights; estimated: number[][]; operator: number[] } {
  const b = bagMeans(d)
  const mixing = d.pi.map((p) => [p, 1 - p])
  const m = toArray(lstsq(mixing, b)) as number[][]
  const n = d.y.length
  const prior = d.pi.reduce((t, p, k) => t + p * d.sizes[k], 0) / n
  const mu = meanOperator ?? m[0].map((v, j) => prior * v - (1 - prior) * m[1][j])
  const x = design(d.x)
  const objective = (theta: unknown) => {
    const t = theta as Value
    const z = matmul(x, t)
    const w = mul(t, tensor([1, 1, 0]))
    return add(sub(mean(sub(softplus(z), mul(z, 0.5))), mul(dot(t, tensor(mu)), 0.5)), mul(sum(square(w)), l2))
  }
  const [w1 = 0, w2 = 0, c = 0] = toFlat(lbfgs(objective, [0, 0, 0], { maxIterations: 200 }).x as Value)
  return {
    weights: [w1, w2, c],
    estimated: [
      [m[1][0], m[1][1]],
      [m[0][0], m[0][1]],
    ],
    operator: mu,
  }
}

/** The true mean operator (1/n) Σ y_i x_i with y in ±1 and features (x₁, x₂, 1). */
export function trueOperator(d: Bags): number[] {
  const s = [0, 0, 0]
  d.x.forEach((row, i) => {
    const sign = d.y[i] === 1 ? 1 : -1
    s[0] += (sign * row[0]) / d.y.length
    s[1] += (sign * row[1]) / d.y.length
    s[2] += sign / d.y.length
  })
  return s
}

/**
 * Inverse calibration (Rüping 2010) on bag means: target logit(π_k), π_k clipped to [clipAt, 1 − clipAt], tube half-width
 * ε / (π_k(1 − π_k)) per bag, and the squared tube loss ½|w|² + C Σ_k max(0, |w·b_k + c − t_k| − ε_k)² minimised by
 * L-BFGS. Stands in for a per-sample `epsilon` in omai-engine's `linearSvr`, which takes one tube width for all rows.
 */
export function invCal(d: Bags, C: number, epsilon: number, clipAt = 0.01): Weights {
  const b = bagMeans(d)
  const p = d.pi.map((v) => Math.min(1 - clipAt, Math.max(clipAt, v)))
  const target = tensor(p.map((v) => Math.log(v / (1 - v))))
  const tube = tensor(p.map((v) => epsilon / (v * (1 - v))))
  const x = tensor(b)
  const objective = (theta: unknown) => {
    const t = theta as Value
    const r = sub(matmul(x, t), target)
    const slack = relu(sub(abs(r), tube))
    const w = mul(t, tensor([1, 1, 0]))
    return add(mul(sum(square(w)), 0.5), mul(sum(square(slack)), C))
  }
  const [w1 = 0, w2 = 0, c = 0] = toFlat(lbfgs(objective, [0, 0, 0], { maxIterations: 300 }).x as Value)
  return [w1, w2, c]
}

/** The proportion loss Σ_k |B_k| KL(π_k ‖ mean prediction of bag k) / n with a softmax-linear model (engine). */
export function proportionLossFit(d: Bags, l2 = 0.003): Weights {
  const data = bagData(d.x, d.bag, { proportions: d.pi.map((p) => [1 - p, p]) })
  const fit = labelProportionClassifier({ l2 }).fit(data)
  const w = fit.params.weights
  // Weights [d + 1][k] row-major: the class-1 score minus the class-0 score is the binary logit.
  return [w[1] - w[0], w[3] - w[2], w[5] - w[4]]
}

/** Logistic regression on the true instance labels (engine `linearModel`; a small penalty keeps separable data finite). */
export function oracleFit(d: Bags, l2 = 0.001): Weights {
  const fit = linearModel({ family: 'binomial', alpha: l2 }).fit({ x: d.x, y: d.y })
  const [w1 = 0, w2 = 0] = fit.params.coef
  return [w1, w2, fit.params.intercept]
}

/** The segment of the line w₁x₁ + w₂x₂ + b = 0 across the square [lo, hi]², or null when the weights are all zero. */
export function boundary(w: Weights, lo: number, hi: number): { x: number[]; y: number[] } | null {
  if (Math.abs(w[0]) < 1e-9 && Math.abs(w[1]) < 1e-9) return null
  if (Math.abs(w[1]) < 1e-9) {
    const x = -w[2] / w[0]
    return { x: [x, x], y: [lo, hi] }
  }
  return { x: [lo, hi], y: [lo, hi].map((v) => -(w[0] * v + w[2]) / w[1]) }
}

/** Accuracy and log loss of a linear score against the hidden labels. */
export function scoreWeights(d: Bags, w: Weights): { accuracy: number; logLoss: number } {
  const f = d.x.map(([a, b]) => w[0] * a + w[1] * b + w[2])
  const p = f.map((v) => 1 / (1 + Math.exp(-v)))
  return {
    accuracy: accuracyScore(
      d.y,
      f.map((v) => (v > 0 ? 1 : 0)),
    ).estimate.value,
    logLoss: logLoss(d.y, p).estimate.value,
  }
}
