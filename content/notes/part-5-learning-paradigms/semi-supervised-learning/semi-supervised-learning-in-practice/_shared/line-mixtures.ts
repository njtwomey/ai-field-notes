/**
 * Figure helpers for two-class problems on the real line whose class-conditional densities are Gaussian mixtures:
 * sampling, the density, and the exact error of a two-Gaussian decision rule. Used to show semi-supervised EM with a
 * correct and a misspecified model (when-semi-supervised-learning-fails).
 */
import { normal } from 'omai-engine/dists'
import { ndtr } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** A key path below seed 0: every draw of a sample comes from `keyFromPath(0, ...path, name)`. */
export type DrawPath = readonly (string | number)[]

const draws = (path: DrawPath, ...name: (string | number)[]) => new Generator(keyFromPath(0, ...path, ...name))

/** One mixture component: weight, mean, standard deviation. */
export type Component = readonly [weight: number, mean: number, sd: number]

/** A two-class problem: equal priors, each class a Gaussian mixture. */
export interface LineMixtureProblem {
  readonly classes: readonly [readonly Component[], readonly Component[]]
}

/** The density of a mixture at each of the points xs, one vector call per component. */
export function mixtureDensities(cs: readonly Component[], xs: readonly number[]): number[] {
  const p = new Array<number>(xs.length).fill(0)
  for (const [w, m, s] of cs) {
    const d = toFlat(normal(m, s).prob(xs))
    for (let i = 0; i < p.length; i++) p[i] += w * d[i]
  }
  return p
}

/** The density of a mixture at x (a scalar formula, for callers that evaluate point by point). */
export function mixtureDensity(cs: readonly Component[], x: number): number {
  let p = 0
  for (const [w, m, s] of cs) p += (w * Math.exp(-0.5 * ((x - m) / s) ** 2)) / (s * Math.sqrt(2 * Math.PI))
  return p
}

/** The mass of a mixture on the interval (a, b). */
function mixtureMass(cs: readonly Component[], a: number, b: number): number {
  const c = toFlat(ndtr(cs.flatMap(([, m, s]) => [(b - m) / s, (a - m) / s])))
  return cs.reduce((p, [w], j) => p + w * (c[2 * j] - c[2 * j + 1]), 0)
}

/** n draws from a mixture, from the keys at `path`. */
export function drawMixture(cs: readonly Component[], path: DrawPath, n: number): number[] {
  if (n === 0) return []
  const u = toFlat(draws(path, 'component').uniform([n]))
  const z = toFlat(draws(path, 'value').normal([n]))
  return u.map((v, i) => {
    let acc = 0
    for (const [w, m, sd] of cs) {
      acc += w
      if (v <= acc) return m + sd * z[i]
    }
    const [, m, sd] = cs[cs.length - 1]
    return m + sd * z[i]
  })
}

/** A sample: m labelled points per class and u unlabelled points with equal class priors, from the keys at `path`. */
export function drawLineSample(
  problem: LineMixtureProblem,
  path: DrawPath,
  perClass: number,
  u: number,
): { x: number[]; labels: number[]; truth: number[] } {
  const l0 = drawMixture(problem.classes[0], [...path, 'labelled', 0], perClass)
  const l1 = drawMixture(problem.classes[1], [...path, 'labelled', 1], perClass)
  const c = toFlat(draws(path, 'class').uniform([Math.max(u, 1)]))
    .slice(0, u)
    .map((v) => (v < 0.5 ? 0 : 1))
  const u0 = drawMixture(problem.classes[0], [...path, 'unlabelled', 0], u)
  const u1 = drawMixture(problem.classes[1], [...path, 'unlabelled', 1], u)
  const xu = c.map((k, i) => (k === 0 ? u0[i] : u1[i]))
  return {
    x: [...l0, ...l1, ...xu],
    labels: [...l0.map(() => 0), ...l1.map(() => 1), ...xu.map(() => -1)],
    truth: [...l0.map(() => 0), ...l1.map(() => 1), ...c],
  }
}

/**
 * A one-dimensional two-class Gaussian rule in the flat layout of `ClassGaussians` with $d = 1$: the priors
 * `weights[k]`, the means `means[k]` and the variances `covariances[k]` of classes 0 and 1. A state of
 * `semiSupervisedMixtureSteps` on the line is one.
 */
export interface TwoGaussianRule {
  weights: ArrayLike<number>
  means: ArrayLike<number>
  covariances: ArrayLike<number>
}

/**
 * The points where a two-Gaussian rule switches class: the real roots of
 * $\log \pi_1\Gauss(x \mid \mu_1, \sigma_1^2) = \log \pi_0\Gauss(x \mid \mu_0, \sigma_0^2)$, sorted.
 */
export function ruleBoundaries(rule: TwoGaussianRule): number[] {
  const p0 = rule.weights[0]
  const p1 = rule.weights[1]
  const m0 = rule.means[0]
  const m1 = rule.means[1]
  const v0 = rule.covariances[0]
  const v1 = rule.covariances[1]
  // f(x) = log p1 - log p0 = a x^2 + b x + c
  const a = 0.5 / v0 - 0.5 / v1
  const b = m1 / v1 - m0 / v0
  const c = Math.log(p1 / p0) - 0.5 * Math.log(v1 / v0) - (m1 * m1) / (2 * v1) + (m0 * m0) / (2 * v0)
  if (Math.abs(a) < 1e-12) return Math.abs(b) < 1e-12 ? [] : [-c / b]
  const disc = b * b - 4 * a * c
  if (disc < 0) return []
  const r = Math.sqrt(disc)
  return [(-b - r) / (2 * a), (-b + r) / (2 * a)].sort((u, v) => u - v)
}

/** The class a two-Gaussian rule gives at x. */
export function ruleClass(rule: TwoGaussianRule, x: number): number {
  const l = [0, 1].map(
    (k) =>
      Math.log(rule.weights[k]) -
      0.5 * Math.log(rule.covariances[k]) -
      (x - rule.means[k]) ** 2 / (2 * rule.covariances[k]),
  )
  return l[1] > l[0] ? 1 : 0
}

/** The exact error of a two-Gaussian rule on the problem (equal true priors). */
export function ruleError(problem: LineMixtureProblem, rule: TwoGaussianRule): number {
  const cuts = [-Infinity, ...ruleBoundaries(rule), Infinity]
  let e = 0
  for (let i = 0; i + 1 < cuts.length; i++) {
    const a = cuts[i]
    const b = cuts[i + 1]
    const mid =
      Number.isFinite(a) && Number.isFinite(b)
        ? (a + b) / 2
        : Number.isFinite(a)
          ? a + 1
          : Number.isFinite(b)
            ? b - 1
            : 0
    const k = ruleClass(rule, mid)
    e += 0.5 * mixtureMass(problem.classes[1 - k], a, b)
  }
  return e
}

/** The Bayes error of the problem, by a fine grid (the densities are smooth). */
export function bayesError(problem: LineMixtureProblem, range: readonly [number, number] = [-12, 12]): number {
  const n = 6000
  const dx = (range[1] - range[0]) / n
  const xs = Array.from({ length: n }, (_, i) => range[0] + (i + 0.5) * dx)
  const p0 = mixtureDensities(problem.classes[0], xs)
  const p1 = mixtureDensities(problem.classes[1], xs)
  let e = 0
  for (let i = 0; i < n; i++) e += 0.5 * Math.min(p0[i], p1[i]) * dx
  return e
}
