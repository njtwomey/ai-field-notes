/**
 * A binary classifier whose scores are beta-distributed within each class, with its exact truths: the class
 * densities, the true posterior P(y = 1 | s), the beta calibration parameters (a, b, c) that reproduce it in closed
 * form, and the best logistic calibration map σ(γ s + δ) under the same score distribution. Seeded samples of
 * (score, label) pairs come from the same situation. Every general method is an omai-engine call.
 */

import { beta as betaDistribution } from 'omai-engine/dists'
import { plattScaling, reviveCalibrator } from 'omai-engine/learn'
import { lbeta } from 'omai-engine/numerics/special'
import { bernoulli, beta as betaDraws, foldIn, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

/** The generating situation: each class's beta shapes and the prior P(y = 1). */
export type Situation = {
  /** Shapes of the positives' scores, s | y = 1 ~ Beta(alpha1, beta1). */
  readonly alpha1: number
  readonly beta1: number
  /** Shapes of the negatives' scores, s | y = 0 ~ Beta(alpha0, beta0). */
  readonly alpha0: number
  readonly beta0: number
  /** The prior π₁ = P(y = 1), in (0, 1). */
  readonly prior: number
}

/** Parameters of a beta calibration map, logit μ(s) = a ln s − b ln(1 − s) + c. */
export interface BetaMap {
  readonly a: number
  readonly b: number
  readonly c: number
}

/** The named situations the figures open on and offer as presets. */
export const SITUATIONS = {
  overconfident: { alpha1: 1, beta1: 0.5, alpha0: 0.5, beta0: 1, prior: 0.5 },
  skewed: { alpha1: 3, beta1: 1, alpha0: 1, beta0: 2, prior: 0.5 },
  calibrated: { alpha1: 2, beta1: 1, alpha0: 1, beta0: 2, prior: 0.5 },
  central: { alpha1: 12, beta1: 8, alpha0: 8, beta0: 12, prior: 0.5 },
} as const satisfies Record<string, Situation>
export type SituationName = keyof typeof SITUATIONS

/** Labels of the presets, for a `Choice`. */
export const SITUATION_LABELS: Record<SituationName, string> = {
  overconfident: 'overconfident',
  skewed: 'skewed',
  calibrated: 'already calibrated',
  central: 'scores near ½',
}

/** The preset a situation equals, if any. */
export function presetOf(s: Situation): SituationName | undefined {
  const same = (p: Situation) =>
    p.alpha1 === s.alpha1 && p.beta1 === s.beta1 && p.alpha0 === s.alpha0 && p.beta0 === s.beta0 && p.prior === s.prior
  return (Object.keys(SITUATIONS) as SituationName[]).find((k) => same(SITUATIONS[k]))
}

/** Scores in (0, 1) for drawing curves: dense near the ends, where the maps bend fastest. */
export const SCORE_GRID: number[] = (() => {
  const n = 400
  return Array.from({ length: n }, (_, i) => {
    const u = (i + 0.5) / n
    // A smooth map of [0, 1] onto itself with extra points near 0 and 1.
    return u - Math.sin(2 * Math.PI * u) / (2 * Math.PI)
  }).map((s) => Math.min(Math.max(s, 1e-5), 1 - 1e-5))
})()

/**
 * The beta calibration map that equals the posterior of a situation: a = α₁ − α₀, b = β₀ − β₁ and
 * c = ln B(α₀, β₀) − ln B(α₁, β₁) + ln(π₁ / π₀).
 */
export function trueBetaMap(s: Situation): BetaMap {
  const lb = (p: number, q: number) => item(lbeta(p, q)) as number
  return {
    a: s.alpha1 - s.alpha0,
    b: s.beta0 - s.beta1,
    c: lb(s.alpha0, s.beta0) - lb(s.alpha1, s.beta1) + Math.log(s.prior / (1 - s.prior)),
  }
}

/** The beta calibration map μ(s; a, b, c) at the scores. */
export function betaMapAt(map: BetaMap, scores: readonly number[]): number[] {
  return toFlat(reviveCalibrator('beta', { a: map.a, b: map.b, c: map.c }).predict([...scores]))
}

/** The score where a beta map crosses 1/2 (μ(m) = 1/2), by bisection; undefined when it never does. */
export function midpointOf(map: BetaMap): number | undefined {
  const z = (s: number) => map.a * Math.log(s) - map.b * Math.log1p(-s) + map.c
  let lo = 1e-12
  let hi = 1 - 1e-12
  if (z(lo) > 0 || z(hi) < 0) return undefined
  for (let i = 0; i < 100; i++) {
    const mid = (lo + hi) / 2
    if (z(mid) < 0) lo = mid
    else hi = mid
  }
  return (lo + hi) / 2
}

/** The class densities p(s | y = 1) and p(s | y = 0) at the scores (omai-engine's beta distribution). */
export function classDensities(s: Situation, scores: readonly number[]): { pos: number[]; neg: number[] } {
  return {
    pos: toFlat(betaDistribution(s.alpha1, s.beta1).prob([...scores])),
    neg: toFlat(betaDistribution(s.alpha0, s.beta0).prob([...scores])),
  }
}

/** The true posterior P(y = 1 | s) = π₁ p₁(s) / (π₁ p₁(s) + π₀ p₀(s)) at the scores, from the densities. */
export function posteriorAt(s: Situation, scores: readonly number[]): number[] {
  // In log space, so that densities that overflow at the ends still give the right ratio.
  const lp = toFlat(betaDistribution(s.alpha1, s.beta1).logProb([...scores]))
  const ln = toFlat(betaDistribution(s.alpha0, s.beta0).logProb([...scores]))
  const odds = Math.log(s.prior / (1 - s.prior))
  return lp.map((v, i) => 1 / (1 + Math.exp(-(v - (ln[i] ?? 0) + odds))))
}

/**
 * The score axis cut into cells, each with its probability mass under either class (from the beta CDFs) and a
 * representative score: the population version of a calibration set, with every score weighted by how often it occurs.
 * Cells are equal in logit(s) over [−14, 14], with the two tails as end cells, so piled-up ends are resolved.
 */
function scoreCells(s: Situation, cells = 500): { score: number[]; pos: number[]; neg: number[] } {
  const L = 14
  const edges = [0, ...Array.from({ length: cells + 1 }, (_, i) => 1 / (1 + Math.exp(L - (2 * L * i) / cells))), 1]
  const cdf1 = toFlat(betaDistribution(s.alpha1, s.beta1).cdf(edges))
  const cdf0 = toFlat(betaDistribution(s.alpha0, s.beta0).cdf(edges))
  const score: number[] = []
  const pos: number[] = []
  const neg: number[] = []
  for (let i = 0; i + 1 < edges.length; i++) {
    const lo = Math.max(edges[i] ?? 0, 1e-9)
    const hi = Math.min(edges[i + 1] ?? 1, 1 - 1e-9)
    // The cell's middle in logit space.
    const mid = 1 / (1 + Math.sqrt(((1 - lo) / lo) * ((1 - hi) / hi)))
    score.push(mid)
    pos.push(s.prior * Math.max((cdf1[i + 1] ?? 0) - (cdf1[i] ?? 0), 0))
    neg.push((1 - s.prior) * Math.max((cdf0[i + 1] ?? 0) - (cdf0[i] ?? 0), 0))
  }
  return { score, pos, neg }
}

/** The logistic calibration map σ(γ s + δ) that minimises the expected log loss, with its parameters. */
export interface LogisticMap {
  readonly gamma: number
  readonly delta: number
}

/** σ(γ s + δ) at the scores. */
export function logisticMapAt(map: LogisticMap, scores: readonly number[]): number[] {
  return scores.map((v) => 1 / (1 + Math.exp(-(map.gamma * v + map.delta))))
}

/**
 * The best logistic calibration map of a situation: omai-engine's `plattScaling` fitted to the plain labels
 * (`targets: 'labels'`, the maximum likelihood logistic fit) on every score cell twice, once as a positive and once as
 * a negative, weighted by the cell's mass under each class. This is the map logistic calibration tends to as the calibration set
 * grows.
 */
export function bestLogisticMap(s: Situation): LogisticMap {
  const cells = scoreCells(s)
  const scores = cells.score.flatMap((v) => [v, v])
  const labels = cells.score.flatMap(() => [1, 0])
  const weights = cells.pos.flatMap((p, i) => [p, cells.neg[i] ?? 0])
  try {
    // Platt's map is p = 1 / (1 + exp(a s + b)), so gamma = −a and delta = −b.
    const { a, b } = plattScaling(scores, labels, { weights, targets: 'labels' }).params
    return { gamma: -a, delta: -b }
  } catch {
    return { gamma: Number.NaN, delta: Number.NaN }
  }
}

/**
 * The expected log loss, in nats per case, of calibrated probabilities q(s) under a situation (a sum over the score
 * cells). With q the true posterior it is the smallest log loss any map can reach.
 */
export function expectedLogLoss(s: Situation, q: (scores: readonly number[]) => number[]): number {
  const cells = scoreCells(s)
  const p = q(cells.score)
  const eps = 1e-15
  return cells.score.reduce((sum, _, i) => {
    const qi = Math.min(Math.max(p[i] ?? 0.5, eps), 1 - eps)
    return sum - (cells.pos[i] ?? 0) * Math.log(qi) - (cells.neg[i] ?? 0) * Math.log(1 - qi)
  }, 0)
}

/**
 * A seeded sample of n (score, label) pairs: labels from Bernoulli(π₁), then each score from its class's beta. Stream
 * `stream` keeps calibration and test samples apart; the same (seed, stream) gives the same sample.
 */
export function sampleScores(
  s: Situation,
  n: number,
  seed: number,
  stream: number,
): { scores: number[]; labels: number[] } {
  const k = keyFromPath(seed, 7, stream)
  const labels = toFlat(bernoulli(foldIn(k, 0), s.prior, [n])).map((v) => (v ? 1 : 0))
  const pos = toFlat(betaDraws(foldIn(k, 1), [n], s.alpha1, s.beta1))
  const neg = toFlat(betaDraws(foldIn(k, 2), [n], s.alpha0, s.beta0))
  // A beta draw with a small shape can round to exactly 0 or 1; keep scores strictly inside (0, 1).
  const clip = (v: number) => Math.min(Math.max(v, 1e-12), 1 - 1e-12)
  return { scores: labels.map((y, i) => clip(y ? (pos[i] ?? 0.5) : (neg[i] ?? 0.5))), labels }
}
