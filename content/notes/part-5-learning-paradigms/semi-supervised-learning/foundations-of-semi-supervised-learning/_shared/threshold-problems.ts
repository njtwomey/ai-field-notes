/**
 * Learning a threshold on the real line with and without unlabelled data (Balcan and Blum, 2010, §2; Ben-David, Lu and
 * Pál, 2008, §6.2), composed from engine calls: the two problems (two unit-variance Gaussian classes at ±s/2, and
 * uniform inputs labelled by a true boundary t*) with their exact risks from omai `dists`, seeded draws from omai
 * `random`, and the unlabelled density as omai's Gaussian KDE.
 *
 * The class is h_t(x) = 1[x > t]. The supervised learner takes the first interval of thresholds with the fewest
 * training errors, bounded by consecutive labelled points (or the domain), and returns its midpoint. The
 * semi-supervised learner returns, among the troughs of the KDE of the unlabelled inputs, the one with the fewest
 * training errors, the deepest on a tie; with no density or no trough it returns the supervised midpoint.
 */
import { normal } from 'omai-engine/dists'
import { bernoulli, foldIn, normal as normalDraws, uniform, type Key } from 'omai-engine/random'
import { gaussianKde } from 'omai-engine/stats'
import { add, item, linspace, mul, toFlat } from 'omai-engine/tensor'

/** A threshold problem on the line: its domain, Bayes threshold and risk, the risk of any threshold, and its draws. */
export interface LineProblem {
  readonly domain: readonly [number, number]
  readonly bayes: number
  readonly bayesRisk: number
  risk(t: number): number
  /** The input density on a grid of points. */
  density(x: readonly number[]): number[]
  /** n draws of class c. */
  drawClass(key: Key, c: 0 | 1, n: number): number[]
  /** n unlabelled inputs. */
  drawInput(key: Key, n: number): number[]
}

const STANDARD = normal(0, 1)
const Phi = (x: number) => item(STANDARD.cdf(x))

/** Two unit-variance Gaussian classes at ±s/2 with equal priors, on the domain [−s/2 − 4, s/2 + 4]. */
export function clustersProblem(separation: number): LineProblem {
  const h = separation / 2
  const left = normal(-h, 1)
  const right = normal(h, 1)
  return {
    domain: [-h - 4, h + 4],
    bayes: 0,
    bayesRisk: Phi(-h),
    risk: (t) => 0.5 * (1 - Phi(t + h)) + 0.5 * Phi(t - h),
    density: (x) => toFlat(mul(add(left.prob(x), right.prob(x)), 0.5)),
    drawClass: (key, c, n) => toFlat(normalDraws(key, [n], { loc: c === 0 ? -h : h })),
    drawInput: (key, n) => {
      const side = toFlat(bernoulli(foldIn(key, 0), 0.5, [n]))
      const z = toFlat(normalDraws(foldIn(key, 1), [n]))
      return z.map((v, i) => v + (side[i] ? h : -h))
    },
  }
}

/** x ~ Unif(0, 1) labelled 1[x > t*], t* clipped to [0.01, 0.99]; Bayes risk 0. */
export function uniformProblem(boundary: number): LineProblem {
  const t = Math.min(Math.max(boundary, 0.01), 0.99)
  return {
    domain: [0, 1],
    bayes: t,
    bayesRisk: 0,
    risk: (x) => Math.abs(Math.min(Math.max(x, 0), 1) - t),
    density: (x) => x.map((v) => (v >= 0 && v <= 1 ? 1 : 0)),
    drawClass: (key, c, n) =>
      toFlat(c === 0 ? uniform(key, [n], { low: 0, high: t }) : uniform(key, [n], { low: t, high: 1 })),
    drawInput: (key, n) => toFlat(uniform(key, [n])),
  }
}

/** One draw: u unlabelled inputs and m labelled points of each class. */
export interface LineDraw {
  readonly unlabelled: number[]
  readonly class0: number[]
  readonly class1: number[]
}

/** Draw u unlabelled inputs and m labelled points per class from sub-keys of `key`. */
export function drawLine(key: Key, problem: LineProblem, unlabelled: number, perClass: number): LineDraw {
  return {
    unlabelled: unlabelled > 0 ? problem.drawInput(foldIn(key, 0), unlabelled) : [],
    class0: problem.drawClass(foldIn(key, 1), 0, perClass),
    class1: problem.drawClass(foldIn(key, 2), 1, perClass),
  }
}

/** Points of the density grid. */
export const DENSITY_POINTS = 200

/**
 * The Gaussian KDE of the unlabelled inputs (Silverman's factor) on an even grid over the domain; null for fewer than
 * two inputs or constant inputs, where no estimate exists.
 */
export function unlabelledDensity(
  u: readonly number[],
  domain: readonly [number, number],
): { x: number[]; f: number[] } | null {
  if (u.length < 2 || u.every((v) => v === u[0])) return null
  const x = toFlat(linspace(domain[0], domain[1], DENSITY_POINTS))
  return { x, f: toFlat(gaussianKde([...u], { bandwidth: 'silverman' }).evaluate(x)) }
}

type Sample = { x: number[]; y: number[] }

/** The first interval of empirical risk minimisers of h_t(x) = 1[x > t], clipped to the domain. */
function ermInterval(sample: Sample, domain: readonly [number, number]): { lo: number; hi: number } {
  const n = sample.x.length
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => sample.x[a] - sample.x[b] || a - b)
  let errors = sample.y.filter((c) => c === 0).length
  let best = errors
  let at = 0
  for (let g = 1; g <= n; g++) {
    errors += sample.y[order[g - 1]] === 0 ? -1 : 1
    if (errors < best) {
      best = errors
      at = g
    }
  }
  return {
    lo: at === 0 ? domain[0] : Math.max(domain[0], sample.x[order[at - 1]]),
    hi: at === n ? domain[1] : Math.min(domain[1], sample.x[order[at]]),
  }
}

/** The supervised learner: the midpoint of the first interval of empirical risk minimisers. */
function thresholdErm(sample: Sample, domain: readonly [number, number]): number {
  const { lo, hi } = ermInterval(sample, domain)
  return (lo + hi) / 2
}

/** Training errors of h_t on a labelled sample. */
function thresholdErrors(sample: Sample, t: number): number {
  return sample.x.filter((x, i) => (x > t ? 1 : 0) !== sample.y[i]).length
}

/** The semi-supervised learner: the trough of the unlabelled density with the fewest training errors, deepest on a tie. */
function lowDensityThreshold(
  sample: Sample,
  density: { x: number[]; f: number[] } | null,
  domain: readonly [number, number],
): number {
  if (!density) return thresholdErm(sample, domain)
  const { x, f } = density
  let best = -1
  let bestErrors = Infinity
  for (let j = 1; j < x.length - 1; j++) {
    if (!(f[j] <= f[j - 1] && f[j] <= f[j + 1])) continue
    const errors = thresholdErrors(sample, x[j])
    if (errors < bestErrors || (errors === bestErrors && f[j] < f[best])) {
      best = j
      bestErrors = errors
    }
  }
  return best < 0 ? thresholdErm(sample, domain) : x[best]
}

/** Both learners on the first m labelled points of each class and the draw's unlabelled density. */
export function fitBoth(
  problem: LineProblem,
  draw: LineDraw,
  m: number,
  density: { x: number[]; f: number[] } | null,
): { supervised: number; semiSupervised: number } {
  const a = draw.class0.slice(0, m)
  const b = draw.class1.slice(0, m)
  const sample = { x: [...a, ...b], y: [...a.map(() => 0), ...b.map(() => 1)] }
  return {
    supervised: thresholdErm(sample, problem.domain),
    semiSupervised: lowDensityThreshold(sample, density, problem.domain),
  }
}

/** Mean risk and standard error of both learners per labelled size, over repeated draws (repeat r from foldIn(key, r)). */
export function thresholdLearningCurve(
  key: Key,
  problem: LineProblem,
  options: { perClass: readonly number[]; unlabelled: number; repeats: number },
): { supervised: { mean: number; se: number }[]; semiSupervised: { mean: number; se: number }[] } {
  const sizes = [...options.perClass]
  const top = Math.max(...sizes)
  const R = options.repeats
  const risks = sizes.map(() => ({ a: [] as number[], b: [] as number[] }))
  for (let r = 0; r < R; r++) {
    const draw = drawLine(foldIn(key, r), problem, options.unlabelled, top)
    const density = unlabelledDensity(draw.unlabelled, problem.domain)
    sizes.forEach((m, j) => {
      const fit = fitBoth(problem, draw, m, density)
      risks[j].a.push(problem.risk(fit.supervised))
      risks[j].b.push(problem.risk(fit.semiSupervised))
    })
  }
  const point = (v: number[]) => {
    const mean = v.reduce((s, x) => s + x, 0) / v.length
    const variance = v.length > 1 ? v.reduce((s, x) => s + (x - mean) ** 2, 0) / (v.length - 1) : 0
    return { mean, se: Math.sqrt(variance / v.length) }
  }
  return { supervised: risks.map((r) => point(r.a)), semiSupervised: risks.map((r) => point(r.b)) }
}
