/**
 * Second-order (Newton) boosting statistics for the figures of this category: per-row gradients and Hessians of a loss
 * by omai's autodiff, the gradient and Hessian sums on each side of every threshold of one feature, and the regularised
 * split gain and leaf values that XGBoost and the histogram boosters rank splits by.
 */
import { grad, hvp } from 'omai-engine/autodiff'
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { gradientBoostingClassifier } from 'omai-engine/ensembles'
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
  const scores = stagedRaw(model.params, x).map((f) => Array.from(f))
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

/** The structure score of one leaf, G^2 / (H + lambda): twice the loss decrease its Newton value buys. */
const score = (G: number, H: number, lambda: number) => (G * G) / (H + lambda)

/** Gradient and Hessian sums on each side of a split. */
export type SideSums = { GL: number; HL: number; GR: number; HR: number }

/** Sums of g and h over the rows with x <= threshold (left) and the rest (right). */
export function sideSums(
  x: readonly number[],
  g: readonly number[],
  h: readonly number[],
  threshold: number,
): SideSums {
  let GL = 0
  let HL = 0
  let GR = 0
  let HR = 0
  x.forEach((v, i) => {
    if (v <= threshold) {
      GL += g[i]
      HL += h[i]
    } else {
      GR += g[i]
      HR += h[i]
    }
  })
  return { GL, HL, GR, HR }
}

/**
 * The second-order gain of a split, before the per-leaf penalty gamma:
 * (G_L^2 / (H_L + lambda) + G_R^2 / (H_R + lambda) - G^2 / (H + lambda)) / 2. NaN when either side's Hessian sum is
 * below minChildWeight (XGBoost's `min_child_weight`).
 */
export function newtonGain(s: SideSums, lambda: number, minChildWeight = 0): number {
  if (s.HL < minChildWeight || s.HR < minChildWeight || s.HL === 0 || s.HR === 0) return Number.NaN
  const G = s.GL + s.GR
  const H = s.HL + s.HR
  return (score(s.GL, s.HL, lambda) + score(s.GR, s.HR, lambda) - score(G, H, lambda)) / 2
}

/**
 * Stand-in for a missing engine function (`newtonSplitScan`, see OMAI_ENGINE_GAPS.md): every threshold of one feature
 * (midpoints between distinct sorted values) with its gain, scanned once over the sorted rows.
 */
export function newtonSplitScan(
  x: readonly number[],
  g: readonly number[],
  h: readonly number[],
  lambda: number,
  minChildWeight = 0,
): { thresholds: number[]; gains: number[] } {
  const order = x.map((_, i) => i).sort((a, b) => x[a] - x[b])
  const G = g.reduce((a, v) => a + v, 0)
  const H = h.reduce((a, v) => a + v, 0)
  const thresholds: number[] = []
  const gains: number[] = []
  let GL = 0
  let HL = 0
  for (let k = 0; k < order.length - 1; k++) {
    const i = order[k]
    GL += g[i]
    HL += h[i]
    const here = x[i]
    const next = x[order[k + 1]]
    if (here === next) continue
    thresholds.push((here + next) / 2)
    gains.push(newtonGain({ GL, HL, GR: G - GL, HR: H - HL }, lambda, minChildWeight))
  }
  return { thresholds, gains }
}
