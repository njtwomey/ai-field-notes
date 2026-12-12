/**
 * Figure-specific simulations for the learning-from-label-proportions notes, composed from omai-engine calls: bags of
 * two Gaussian classes fitted three ways by engine estimators, and the LP-LLP label propagation on XOR bags.
 */
import { bagData, labelProportionClassifier } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { accuracyScore, brierScoreLoss } from 'omai-engine/metrics'
import { cdist } from 'omai-engine/numerics/geometry'
import { solve } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { exp, eye, item, matmul, mul, sigmoid, sub, sum, tensor, toArray, toFlat } from 'omai-engine/tensor'

// ---------------------------------------------------------------------------------------------------------------------
// The proportion loss against soft labels and true labels

const TOTAL = 480
const MEAN: [number, number] = [0.9, 0.4]
/** The L2 penalty of the proportion-loss fit: small, so the fit is close to the unpenalised minimiser. */
const PROPORTION_L2 = 0.003

export type BagSample = { x1: number[]; x2: number[]; y: number[]; bag: number[]; pi: number[] }

/** Weights (w₁, w₂, b) of a logistic model p = σ(w₁x₁ + w₂x₂ + b). */
export type Weights = [number, number, number]

/**
 * Bags of equal size whose positive counts are drawn around one half. Bag k has proportion 1/2 + δ or 1/2 − δ times a
 * uniform draw, alternating so the classes stay balanced overall.
 */
export function makeBags(size: number, spread: number, seed: number): BagSample {
  const g = new Generator(keyFromPath(0, seed))
  const bags = Math.max(2, Math.floor(TOTAL / size))
  const d: BagSample = { x1: [], x2: [], y: [], bag: [], pi: [] }
  for (let k = 0; k < bags; k++) {
    const offset = spread * item(g.uniform([])) * (k % 2 === 0 ? 1 : -1)
    const positives = Math.round((0.5 + offset) * size)
    d.pi.push(positives / size)
    for (let i = 0; i < size; i++) {
      const label = i < positives ? 1 : 0
      const sign = label === 1 ? 1 : -1
      d.x1.push(sign * MEAN[0] + item(g.normal([])))
      d.x2.push(sign * MEAN[1] + item(g.normal([])))
      d.y.push(label)
      d.bag.push(k)
    }
  }
  return d
}

/** The binary logit weights of a fitted `labelProportionClassifier`, whose weights are [d + 1][2] row-major. */
function binaryLogit(weights: readonly number[]): Weights {
  return [weights[1] - weights[0], weights[3] - weights[2], weights[5] - weights[4]]
}

/**
 * Logistic regression fitted three ways on the same bags: the proportion loss on bag-mean predictions
 * (`labelProportionClassifier`, Σ_k |B_k| KL(π_k ‖ p̄_k)/n, which has the minimiser of Σ_k |B_k|/n · BCE(π_k, p̄_k)), each
 * instance given its bag's proportion as a soft label (`linearModel` with fractional targets), and the true labels.
 */
export function proportionFits(d: BagSample): { proportion: Weights; inherit: Weights; oracle: Weights } {
  const x = d.x1.map((v, i) => [v, d.x2[i]])
  const proportions = d.pi.map((p) => [1 - p, p])
  const proportion = binaryLogit(
    labelProportionClassifier({ l2: PROPORTION_L2 }).fit(bagData(x, d.bag, { proportions })).params.weights,
  )
  const logistic = (y: number[]): Weights => {
    const fit = linearModel({ family: 'binomial', alpha: 0 }).fit({ x, y })
    const [w1 = 0, w2 = 0] = fit.params.coef
    return [w1, w2, fit.params.intercept]
  }
  const inherit = logistic(d.bag.map((k) => d.pi[k]))
  const oracle = logistic(d.y)
  return { proportion, inherit, oracle }
}

/** Accuracy and Brier score of logistic weights on the true instance labels. */
export function scoreFit(d: BagSample, w: Weights): { accuracy: number; brier: number } {
  const x = tensor(d.x1.map((v, i) => [v, d.x2[i], 1]))
  const p = toFlat(sigmoid(matmul(x, w)))
  return {
    accuracy: accuracyScore(
      d.y,
      p.map((v) => (v > 0.5 ? 1 : 0)),
    ).estimate.value,
    brier: brierScoreLoss(d.y, p).estimate.value,
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// LP-LLP on XOR bags

/** The paper's two bag-proportion configurations for three bags. */
export const CONFIGS = { A: [0.6, 0.4, 0.5], B: [0.85, 0.25, 0.4] } as const
export type Config = keyof typeof CONFIGS

export type XorBags = { x1: number[]; x2: number[]; y: number[]; bag: number[]; counts: number[] }

/** XOR data: class 1 at corners (0, 0) and (10, 10), class 0 at (0, 10) and (10, 0), unit covariance. */
export function xorBags(n: number, config: Config, seed: number): XorBags {
  const g = new Generator(keyFromPath(0, seed))
  const per = Math.floor(n / 3)
  const d: XorBags = { x1: [], x2: [], y: [], bag: [], counts: [] }
  CONFIGS[config].forEach((p, k) => {
    const positives = Math.round(p * per)
    d.counts.push(positives)
    for (let i = 0; i < per; i++) {
      const label = i < positives ? 1 : 0
      const corner = item(g.uniform([])) < 0.5
      const [cx, cy] = label === 1 ? (corner ? [0, 0] : [10, 10]) : corner ? [0, 10] : [10, 0]
      d.x1.push(cx + item(g.normal([])))
      d.x2.push(cy + item(g.normal([])))
      d.y.push(label)
      d.bag.push(k)
    }
  })
  return d
}

/**
 * LP-LLP (Poyiadzi, Santos-Rodriguez and Twomey 2018): soft labels start at each point's bag proportion, propagate
 * through P = (1 − α)(I − αS)⁻¹ with S = D⁻¹W and W the RBF affinities, then are projected onto the bag-mass constraints
 * and the box [0, 1] by alternating projections; repeated `rounds` times. Also returns propagation alone.
 */
export function lpLlp(
  d: XorBags,
  proportions: readonly number[],
  alpha: number,
  gamma: number,
  rounds = 10,
  sweeps = 100,
): { labels: number[]; propagated: number[] } {
  const n = d.y.length
  const points = d.x1.map((v, i) => [v, d.x2[i]])
  const offDiagonal = sub(1, eye(n))
  const w = mul(exp(mul(cdist(points, points, 'sqeuclidean'), -gamma)), offDiagonal)
  // S = D⁻¹W; rows with no weight (isolated points) keep their own value.
  const degree = toFlat(sum(w, 1))
  const rows = toArray(w) as number[][]
  const m = rows.map((row, i) => row.map((v, j) => (i === j ? 1 : 0) - (degree[i] > 0 ? (alpha * v) / degree[i] : 0)))
  const propagator = toArray(mul(solve(m, eye(n)), 1 - alpha)) as number[][]
  const propagate = (f: number[]) => toFlat(matmul(propagator, f))
  const members = proportions.map((_, k) => d.bag.flatMap((b, i) => (b === k ? [i] : [])))
  const project = (f: number[]) => {
    const out = [...f]
    for (let s = 0; s < sweeps; s++) {
      members.forEach((idx, k) => {
        const shift = (d.counts[k] - idx.reduce((t, i) => t + out[i], 0)) / idx.length
        for (const i of idx) out[i] += shift
      })
      for (let i = 0; i < n; i++) out[i] = Math.min(1, Math.max(0, out[i]))
    }
    return out
  }
  const start = d.bag.map((k) => proportions[k])
  let f = start
  for (let t = 0; t < rounds; t++) f = project(propagate(f))
  return { labels: f, propagated: propagate(start) }
}
