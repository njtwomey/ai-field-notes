/**
 * The synthetic growth-chart data of the GAMLSS figures: a positive measurement against age (years, 0 to 18) drawn from
 * a Box–Cox Cole–Green (LMS) law BCCG(μ(a), σ(a), ν(a)) (Cole and Green 1992) whose median, spread and skewness all
 * change with age. μ is close to the median (an infant phase, steady growth and a pubertal spurt), σ to the coefficient
 * of variation (rising through childhood) and ν is the Box–Cox power (1 at birth, symmetric; negative in adolescence,
 * right-skewed).
 *
 * Stands in for a missing engine dataset (OMAI_ENGINE_GAPS.md LT-1: `datasets.growthChart({ n })` with its truth). The
 * parameter curves are aifn-methods' `GROWTH_TRUTH` (data/synthetic/growth-chart.ts), copied; the ages and the levels
 * of the measurements are drawn from omai-engine keys, so a seed gives other data than aifn's stream did. Centiles are
 * the quantiles of omai's `boxCoxColeGreen`.
 */
import { boxCoxColeGreen } from 'omai-engine/dists'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

const logistic = (t: number) => 1 / (1 + Math.exp(-t))

/** μ(a): close to the median. */
const mu = (a: number) => 3.4 + 8.6 * (1 - Math.exp(-a)) + 2.1 * a + 22 * logistic((a - 13) / 1.5)
/** σ(a): close to the coefficient of variation. */
const sigma = (a: number) => 0.1 + 0.08 * logistic((a - 9) / 2)
/** ν(a): the Box–Cox power; 1 is symmetric, below 1 right-skewed. */
const nu = (a: number) => 1 - 2 * logistic((a - 9) / 2.5)

/** The level-p quantile at each age, p a number in (0, 1) or one level per age. */
const quantiles = (ages: readonly number[], p: number | readonly number[]): number[] =>
  Array.from(toFlat(boxCoxColeGreen(ages.map(mu), ages.map(sigma), ages.map(nu)).ppf(p)))

/** The 100p-th centile at each age, p in (0, 1). */
function centiles(ages: readonly number[], p: number): number[] {
  return quantiles(ages, p)
}

/** The law of {@link growthChart}: the BCCG parameter curves over age in years and the centiles they imply. */
export const GROWTH_TRUTH = {
  ages: [0, 18] as const,
  mu,
  sigma,
  nu,
  centiles,
  /** The 100p-th centile at age a. */
  centile: (a: number, p: number): number => centiles([a], p)[0],
}

/**
 * n ages uniform on [0, 18], sorted, and at each age a measurement drawn by inverting the BCCG distribution function at
 * a uniform level.
 */
export function growthChart(seed: number, n: number): { x: number[]; y: number[] } {
  const ages = Float64Array.from(toFlat(new Generator(keyFromPath(seed, 'growth-chart', 'age')).uniform([n], 0, 18)))
  ages.sort()
  const u = toFlat(new Generator(keyFromPath(seed, 'growth-chart', 'level')).uniform([n], 0, 1))
  const x = Array.from(ages)
  return { x, y: quantiles(x, Array.from(u)) }
}
