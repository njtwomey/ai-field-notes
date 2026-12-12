/**
 * The quality measures of the subgroup pages, composed from omai-engine. Subgroup discovery: WRAcc, the binomial test
 * z, lift and χ² from omai-engine/patterns' `subgroupQuality` over `subgroupCounts`, coverage, and the standardised
 * mean shift of a numeric target, each signed by the direction sought and each with an optimistic estimate (the best
 * quality any sub-cover could reach) for branch and bound. Exceptional model mining: a model fitted inside the subgroup
 * against one fitted on the rest (a correlation and least-squares line from omai-engine/stats `cov`, a logistic
 * regression from omai-engine/optim `fitGlm` with its covariance from omai-engine/linear `glmCovariance`, Yule's Q
 * from omai-engine/stats `oddsRatio`), scored by a test statistic or by entropy-weighted difference.
 *
 * omai-engine has the count-based quality functions but no signed directions, no optimistic estimates beyond WRAcc's
 * (inside `subgroupProblem`), no standardised mean shift and no exceptional-model-mining measures: these are recorded
 * as engine gaps.
 */
import { families } from 'omai-engine/dists'
import { binaryEntropy } from 'omai-engine/information'
import { designOf, glmCovariance } from 'omai-engine/linear'
import { fitGlm } from 'omai-engine/optim'
import { type SubgroupCounts, subgroupCounts, subgroupQuality } from 'omai-engine/patterns'
import { cov, mean, std } from 'omai-engine/stats'
import { oddsRatio } from 'omai-engine/stats/tests'
import { add, item, mul, sigmoid, toFlat } from 'omai-engine/tensor'
import { coverCount, type Cover } from './language'

/** Which way the target should be unusual. */
export type Direction = 'higher' | 'lower' | 'both'

/** A quality of covers, with an optimistic estimate when the measure has one. */
export interface QualityMeasure {
  readonly key: string
  readonly name: string
  readonly rows: number
  quality(cover: Cover): number
  bound?(cover: Cover): number
}

const signed = (direction: Direction, d: number) =>
  direction === 'higher' ? d : direction === 'lower' ? -d : Math.abs(d)

/** A measure of the counts of a binary target: `q` and the estimate `b` see omai-engine's `SubgroupCounts`. */
function countMeasure(
  key: string,
  name: string,
  target: readonly number[],
  q: (k: SubgroupCounts) => number,
  b?: (k: SubgroupCounts) => number,
): QualityMeasure {
  const counts = (c: Cover) => subgroupCounts(c, target)
  return {
    key,
    name,
    rows: target.length,
    quality: (c) => {
      const k = counts(c)
      return k.size > 0 ? q(k) : -Infinity
    },
    ...(b
      ? {
          bound: (c: Cover) => {
            const k = counts(c)
            return k.size > 0 ? b(k) : -Infinity
          },
        }
      : {}),
  }
}

/** A count-based omai quality at given counts (0 for an empty subgroup, where omai gives −∞). */
const at = (f: (k: SubgroupCounts) => number, k: SubgroupCounts, size: number, positives: number) =>
  size > 0 ? f({ ...k, size, positives }) : 0

/** The Klösgen family (a = 1: WRAcc; a = 0.5: the binomial test up to scale), with its optimistic estimate. */
function klosgen(key: string, name: string, target: readonly number[], a: 1 | 0.5, direction: Direction, scale = 1) {
  const f = subgroupQuality(a === 1 ? 'wracc' : 'klosgen', a)
  return countMeasure(
    key,
    name,
    target,
    (k) => scale * signed(direction, f(k)),
    (k) => {
      // The best sub-cover keeps only the positives (higher) or only the negatives (lower).
      const up = at(f, k, k.positives, k.positives)
      const down = -at(f, k, k.size - k.positives, 0)
      return scale * (direction === 'higher' ? up : direction === 'lower' ? down : Math.max(up, down))
    },
  )
}

export const wraccQuality = (target: readonly number[], options: { direction?: Direction } = {}) =>
  klosgen('wracc', 'WRAcc', target, 1, options.direction ?? 'higher')

export function binomialQuality(target: readonly number[], options: { direction?: Direction } = {}) {
  const N = target.length
  const p0 = target.reduce((s, v) => s + (v > 0 ? 1 : 0), 0) / Math.max(1, N)
  const scale = p0 > 0 && p0 < 1 ? Math.sqrt(N / (p0 * (1 - p0))) : 0
  return klosgen('binomial', 'Binomial test z', target, 0.5, options.direction ?? 'higher', scale)
}

export function liftQuality(target: readonly number[], options: { minSupport?: number } = {}) {
  const m = Math.max(1, options.minSupport ?? 1)
  const f = subgroupQuality('lift')
  // The best sub-cover of at least m rows: all positives if there are m of them, else the positives padded to m rows.
  return countMeasure('lift', 'Lift', target, f, (k) => at(f, k, Math.max(m, k.positives), k.positives))
}

export function chiSquareQuality(target: readonly number[], options: { direction?: Direction } = {}) {
  const direction = options.direction ?? 'both'
  const f = subgroupQuality('chi-squared') // signed: positive when the subgroup's rate is above the data's
  return countMeasure(
    'chiSquare',
    'χ²',
    target,
    (k) => signed(direction, f(k)),
    (k) => {
      const up = at(f, k, k.positives, k.positives)
      const down = Math.abs(at(f, k, k.size - k.positives, 0))
      return direction === 'higher' ? up : direction === 'lower' ? down : Math.max(up, down)
    },
  )
}

export const coverageQuality = (target: readonly number[]) =>
  countMeasure(
    'coverage',
    'Coverage',
    target,
    (k) => k.size / k.total,
    (k) => k.size / k.total,
  )

/**
 * The standardised mean shift of a numeric target, √n (μ − μ₀)/σ₀ signed by the direction, with the optimistic
 * estimate max_j √j (mean of the j most extreme values − μ₀)/σ₀ over the values the cover holds.
 */
export function meanShiftQuality(values: readonly number[], options: { direction?: Direction } = {}): QualityMeasure {
  const direction = options.direction ?? 'higher'
  const mu0 = mean(values)
  const sd0 = std(values)
  const scale = sd0 > 0 ? 1 / sd0 : 0
  const inside = (c: Cover) => values.filter((_, i) => c[i] === 1)
  const best = (sorted: readonly number[], sign: 1 | -1) => {
    let s = 0
    let out = -Infinity
    sorted.forEach((v, j) => {
      s += v
      out = Math.max(out, Math.sqrt(j + 1) * sign * (s / (j + 1) - mu0))
    })
    return out
  }
  return {
    key: 'meanShift',
    name: 'Mean shift z',
    rows: values.length,
    quality: (c) => {
      const v = inside(c)
      return v.length ? Math.sqrt(v.length) * signed(direction, mean(v) - mu0) * scale : -Infinity
    },
    bound: (c) => {
      const asc = inside(c).sort((a, b) => a - b)
      if (!asc.length) return -Infinity
      const up = direction === 'lower' ? -Infinity : best([...asc].reverse(), 1)
      const down = direction === 'higher' ? -Infinity : best(asc, -1)
      return Math.max(up, down) * scale
    },
  }
}

// ── Exceptional model mining ─────────────────────────────────────────────────────────────────────────────────────

/** A model fitted inside the subgroup, on its complement and on every row. */
export interface ModelFits<F> {
  readonly inside: F
  readonly outside: F
  readonly all: F
}

/** A quality measure that fits a model on each side of a cover. */
export interface ModelMeasure<F, M extends string = string> extends QualityMeasure {
  readonly model: M
  fit(cover: Cover): ModelFits<F>
}

/** Binary entropy in bits of the subgroup's share n/N (omai-engine's `binaryEntropy`). */
const entropyBits = (p: number) => (p > 0 && p < 1 ? item(binaryEntropy(p, { base: 2 })) : 0)
const finiteOr = (v: number) => (Number.isFinite(v) ? v : -Infinity)
const split = (c: Cover, n: number) => {
  const inside: number[] = []
  const outside: number[] = []
  for (let i = 0; i < n; i++) (c[i] === 1 ? inside : outside).push(i)
  return { inside, outside }
}
const pick = (xs: readonly number[], rows: readonly number[]) => rows.map((i) => xs[i] ?? Number.NaN)

/** Moments and least-squares line of a bivariate sample (omai-engine's `mean` and `cov`). */
export interface BivariateFit {
  readonly n: number
  readonly meanX: number
  readonly meanY: number
  readonly varX: number
  readonly varY: number
  readonly cov: number
  readonly rho: number
  readonly intercept: number
  readonly slope: number
  readonly residualVariance: number
  readonly ssx: number
}

function bivariateFit(x: readonly number[], y: readonly number[]): BivariateFit {
  const n = x.length
  if (n < 2)
    return {
      n,
      meanX: n ? (x[0] ?? 0) : Number.NaN,
      meanY: n ? (y[0] ?? 0) : Number.NaN,
      varX: 0,
      varY: 0,
      cov: 0,
      rho: Number.NaN,
      intercept: Number.NaN,
      slope: Number.NaN,
      residualVariance: Number.NaN,
      ssx: 0,
    }
  const [varX = 0, c = 0, , varY = 0] = toFlat(cov(x, y, { ddof: 0 }))
  const meanX = mean(x)
  const meanY = mean(y)
  const slope = varX > 0 ? c / varX : Number.NaN
  return {
    n,
    meanX,
    meanY,
    varX,
    varY,
    cov: c,
    rho: varX > 0 && varY > 0 ? c / Math.sqrt(varX * varY) : Number.NaN,
    intercept: meanY - slope * meanX,
    slope,
    residualVariance: n > 2 ? (n * Math.max(0, varY - slope * c)) / (n - 2) : Number.NaN,
    ssx: n * varX,
  }
}

function bivariate(xs: readonly number[], ys: readonly number[]) {
  const all = bivariateFit(xs, ys)
  return (c: Cover): ModelFits<BivariateFit> => {
    const { inside, outside } = split(c, xs.length)
    return {
      inside: bivariateFit(pick(xs, inside), pick(ys, inside)),
      outside: bivariateFit(pick(xs, outside), pick(ys, outside)),
      all,
    }
  }
}

export function correlationModel(
  xs: readonly number[],
  ys: readonly number[],
  options: { measure?: 'absolute' | 'entropy' | 'fisher-z' } = {},
): ModelMeasure<BivariateFit, 'correlation'> {
  const measure = options.measure ?? 'fisher-z'
  const fit = bivariate(xs, ys)
  const N = xs.length
  return {
    key: `correlation/${measure}`,
    name: `Correlation (${measure})`,
    model: 'correlation',
    rows: N,
    fit,
    quality(c) {
      const n = coverCount(c)
      if (n < 4 || N - n < 4) return -Infinity
      const f = fit(c)
      const d = f.inside.rho - f.outside.rho
      if (measure === 'absolute') return finiteOr(Math.abs(d))
      if (measure === 'entropy') return finiteOr(entropyBits(n / N) * Math.abs(d))
      const z = (r: number) => Math.atanh(Math.max(-0.999999, Math.min(0.999999, r)))
      return finiteOr(Math.abs(z(f.inside.rho) - z(f.outside.rho)) / Math.sqrt(1 / (n - 3) + 1 / (N - n - 3)))
    },
  }
}

export function regressionModel(
  xs: readonly number[],
  ys: readonly number[],
  options: { measure?: 'slope-difference' | 'entropy' | 'cook' } = {},
): ModelMeasure<BivariateFit, 'regression'> {
  const measure = options.measure ?? 'slope-difference'
  const fit = bivariate(xs, ys)
  const N = xs.length
  return {
    key: `regression/${measure}`,
    name: `Regression (${measure})`,
    model: 'regression',
    rows: N,
    fit,
    quality(c) {
      const n = coverCount(c)
      if (n < 3 || N - n < 3) return -Infinity
      const { inside: g, outside: o, all } = fit(c)
      if (measure === 'entropy') return finiteOr(entropyBits(n / N) * Math.abs(g.slope - o.slope))
      if (measure === 'slope-difference')
        return finiteOr(
          Math.abs(g.slope - o.slope) / Math.sqrt(g.residualVariance / g.ssx + o.residualVariance / o.ssx),
        )
      // Cook's distance of deleting the subgroup: XᵀX = [[N, Σx], [Σx, Σx²]] over all rows, p = 2.
      const d0 = all.intercept - o.intercept
      const d1 = all.slope - o.slope
      const sx = N * all.meanX
      const sxx = all.ssx + N * all.meanX * all.meanX
      return finiteOr((N * d0 * d0 + 2 * sx * d0 * d1 + sxx * d1 * d1) / (2 * all.residualVariance))
    },
  }
}

/** A one-feature logistic regression: omai-engine's IRLS `fitGlm`, the slope's variance from `glmCovariance`. */
export interface LogisticFit {
  readonly n: number
  readonly intercept: number
  readonly slope: number
  readonly slopeVariance: number
  readonly rate: number
}

function logisticFit(x: readonly number[], y: readonly number[]): LogisticFit {
  const n = x.length
  if (n === 0) return { n, intercept: Number.NaN, slope: Number.NaN, slopeVariance: Infinity, rate: Number.NaN }
  const rows = x.map((v) => [v])
  try {
    const f = fitGlm(
      { x: rows, y, family: families.binomial(), link: families.logit(), fitIntercept: true, penalty: { l2: 1e-6 } },
      { kind: 'irls' },
      { maxSteps: 50 },
    )
    const slope = toFlat(f.coef)[0] ?? Number.NaN
    const p = toFlat(sigmoid(add(mul(x, slope), f.intercept)))
    const weights = p.map((v) => v * (1 - v))
    const covariance = glmCovariance(designOf({ x: rows, y }, 'logisticFit'), weights, 1, true)
    return { n, intercept: f.intercept, slope, slopeVariance: covariance[0] ?? Infinity, rate: mean(y) }
  } catch {
    return { n, intercept: Number.NaN, slope: Number.NaN, slopeVariance: Infinity, rate: mean(y) }
  }
}

export function logisticModel(
  xs: readonly number[],
  labels: readonly number[],
  options: { measure?: 'wald' | 'entropy' } = {},
): ModelMeasure<LogisticFit, 'classification'> {
  const measure = options.measure ?? 'wald'
  const N = xs.length
  const all = logisticFit(xs, labels)
  const fit = (c: Cover): ModelFits<LogisticFit> => {
    const { inside, outside } = split(c, N)
    return {
      inside: logisticFit(pick(xs, inside), pick(labels, inside)),
      outside: logisticFit(pick(xs, outside), pick(labels, outside)),
      all,
    }
  }
  return {
    key: `classification/${measure}`,
    name: `Logistic regression (${measure})`,
    model: 'classification',
    rows: N,
    fit,
    quality(c) {
      const n = coverCount(c)
      if (n < 5 || N - n < 5) return -Infinity
      const f = fit(c)
      const d = Math.abs(f.inside.slope - f.outside.slope)
      if (measure === 'entropy') return finiteOr(entropyBits(n / N) * d)
      return finiteOr(d / Math.sqrt(f.inside.slopeVariance + f.outside.slopeVariance))
    },
  }
}

/** The 2 × 2 table of two binary columns, [n00, n01, n10, n11], and its Yule's Q (with 0.5 added to each cell). */
export interface AssociationFit {
  readonly n: number
  readonly table: readonly [number, number, number, number]
  readonly q: number
}

function associationOf(t: [number, number, number, number]): AssociationFit {
  const [n00, n01, n10, n11] = t
  // Yule's Q = (OR − 1)/(OR + 1) of the sample odds ratio n11 n00 / (n10 n01) (omai-engine's `oddsRatio`).
  const or = oddsRatio(
    [
      [n11 + 0.5, n10 + 0.5],
      [n01 + 0.5, n00 + 0.5],
    ],
    { kind: 'sample' },
  ).value
  return { n: n00 + n01 + n10 + n11, table: t, q: (or - 1) / (or + 1) }
}

export function associationModel(
  as: readonly number[],
  bs: readonly number[],
  options: { measure?: 'absolute' | 'entropy' } = {},
): ModelMeasure<AssociationFit, 'association'> {
  const measure = options.measure ?? 'entropy'
  const N = as.length
  const cell = (i: number) => ((as[i] ?? 0) !== 0 ? 2 : 0) + ((bs[i] ?? 0) !== 0 ? 1 : 0)
  const total: [number, number, number, number] = [0, 0, 0, 0]
  for (let i = 0; i < N; i++) total[cell(i)] += 1
  const all = associationOf(total)
  const fit = (c: Cover): ModelFits<AssociationFit> => {
    const inside: [number, number, number, number] = [0, 0, 0, 0]
    for (let i = 0; i < N; i++) if (c[i] === 1) inside[cell(i)] += 1
    const outside: [number, number, number, number] = [
      total[0] - inside[0],
      total[1] - inside[1],
      total[2] - inside[2],
      total[3] - inside[3],
    ]
    return { inside: associationOf(inside), outside: associationOf(outside), all }
  }
  return {
    key: `association/${measure}`,
    name: `Association (${measure})`,
    model: 'association',
    rows: N,
    fit,
    quality(c) {
      const n = coverCount(c)
      if (n < 1 || n === N) return -Infinity
      const f = fit(c)
      const d = Math.abs(f.inside.q - f.outside.q)
      return measure === 'entropy' ? entropyBits(n / N) * d : d
    },
  }
}
