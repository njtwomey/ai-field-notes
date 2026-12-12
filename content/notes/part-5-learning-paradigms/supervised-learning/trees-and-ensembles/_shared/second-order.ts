/**
 * Second-order (Newton) boosting statistics for the figures of this category: per-row gradients and Hessians of a loss
 * by omai's autodiff, and the regularised split gain of every threshold of one feature with the gradient and Hessian
 * sums on each side (omai's `newtonSplitScan`), which XGBoost and the histogram boosters rank splits by.
 */
import { grad, hvp } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { gradientBoostingClassifier, newtonSplitScan } from 'omai-engine/ensembles'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { keyFromPath } from 'omai-engine/random'
import { tensor, toFlat } from 'omai-engine/tensor'
import { stagedRaw } from './staged'

/** Rounds of boosting fitted before the split the figures examine. */
export const MAX_ROUNDS = 30

/**
 * Two moons (200 points, noise 0.3) and a model partway through boosting: omai's gradient boosting classifier (depth-2
 * trees, learning rate 0.3) read back after each round, so `scores[m]` are the training log-odds after m rounds.
 */
export function moonsMidBoost(seed: number): { x: number[][]; y: number[]; scores: number[][] } {
  const data = generate(moons, { knobs: { n: 200, noise: 0.3 }, key: keyFromPath(seed, 0) }).data
  const rows = data.x.shape[0] ?? 0
  const flat = toFlat(data.x)
  const x = Array.from({ length: rows }, (_, i) => [flat[2 * i], flat[2 * i + 1]])
  const y = toFlat(data.y)
  const model = gradientBoostingClassifier({ nEstimators: MAX_ROUNDS, maxDepth: 2, learningRate: 0.3 }).fit(
    { x, y },
    { key: keyFromPath(seed, 1) },
  )
  const scores = stagedRaw(model, x).map((f) => Array.from(f))
  return { x, y, scores }
}

/**
 * Gradient g and Hessian h of the summed log loss with respect to each raw score (log-odds) F_i, from omai's autodiff:
 * g is the gradient and, because the loss is a sum over rows, the Hessian is diagonal and h is its product with ones.
 */
export function logLossDerivatives(F: readonly number[], y: readonly number[]): { g: number[]; h: number[] } {
  const loss = (f: Parameters<typeof toFlat>[0]) =>
    binaryCrossEntropyWithLogits(f as unknown as number[], [...y], { reduction: 'sum' })
  return {
    g: toFlat(grad(loss)(tensor([...F]))),
    h: toFlat(
      hvp(
        loss,
        [...F],
        F.map(() => 1),
      ),
    ),
  }
}

/** The best leaf value of a leaf with gradient sum G and Hessian sum H under an L2 penalty lambda: -G / (H + lambda). */
export const newtonLeaf = (G: number, H: number, lambda: number) => -G / (H + lambda)

/** Gradient and Hessian sums on each side of a split. */
export type SideSums = { GL: number; HL: number; GR: number; HR: number }

/** Every threshold of one feature with its gain and the left sums of g and h, as plain arrays, and the totals. */
export type NewtonScan = {
  thresholds: number[]
  gains: number[]
  GL: number[]
  HL: number[]
  G: number
  H: number
}

/**
 * The second-order gain of every threshold of one feature (midpoints between distinct sorted values), from omai's
 * `newtonSplitScan`: (G_L^2 / (H_L + lambda) + G_R^2 / (H_R + lambda) - G^2 / (H + lambda)) / 2, NaN when a side's
 * Hessian sum is below minChildWeight (XGBoost's `min_child_weight`).
 */
export function newtonScan(
  x: readonly number[],
  g: readonly number[],
  h: readonly number[],
  lambda: number,
  minChildWeight = 0,
): NewtonScan {
  const scan = newtonSplitScan([...x], [...g], [...h], { lambda, minChildWeight })
  return {
    thresholds: toFlat(scan.thresholds),
    gains: toFlat(scan.gain),
    GL: toFlat(scan.left.G),
    HL: toFlat(scan.left.H),
    G: g.reduce((a, v) => a + v, 0),
    H: h.reduce((a, v) => a + v, 0),
  }
}

/**
 * The sums and gain of the split at any threshold, read from the scan of the feature `x`: the split sending the rows
 * with x <= threshold left is the scanned one just above the largest such value. With no row on one side there is no
 * split and the gain is NaN.
 */
export function splitAt(scan: NewtonScan, x: readonly number[], threshold: number): SideSums & { gain: number } {
  const below = x.filter((v) => v <= threshold)
  const largest = below.length === 0 ? Number.NEGATIVE_INFINITY : Math.max(...below)
  const k = below.length === 0 ? -1 : scan.thresholds.findIndex((t) => t >= largest)
  const GL = k < 0 ? (below.length === 0 ? 0 : scan.G) : (scan.GL[k] ?? 0)
  const HL = k < 0 ? (below.length === 0 ? 0 : scan.H) : (scan.HL[k] ?? 0)
  return { GL, HL, GR: scan.G - GL, HR: scan.H - HL, gain: k < 0 ? Number.NaN : (scan.gains[k] ?? Number.NaN) }
}
