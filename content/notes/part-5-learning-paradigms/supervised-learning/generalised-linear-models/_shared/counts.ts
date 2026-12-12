/**
 * Count-regression studies for the figures of this category, composed from engine calls: Poisson fits from
 * `omai-engine/linear` (`fitLinear` through `glmFit`), NB2 regression with its dispersion estimated
 * (`negativeBinomialRegression`), the Cameron-Trivedi test (`overdispersionTest`), the families of
 * `omai-engine/dists`, and the bike-sharing counts of `omai-engine/datasets`.
 */

import { generate } from 'omai-engine/data'
import { chi2, families } from 'omai-engine/dists'
import { bikeSharingDaily, glmCurve } from 'omai-engine/datasets'
import type { CoefficientTable } from 'omai-engine/exposition'
import { negativeBinomialRegression, overdispersionTest } from 'omai-engine/linear'
import { keyFromPath, poissonEach, split, uniform } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { glmFit, type GlmFit } from './glm'

const flat = (v: Parameters<typeof toFlat>[0]): number[] => Array.from(toFlat(v))
const sum = (v: readonly number[]) => v.reduce((a, b) => a + b, 0)

/** The upper tail P(χ²_df > s), from the engine's chi-square law. */
export const chiSquareTail = (s: number, df: number): number => item(chi2(df).sf(s))

/** A fitted log-link count model. */
export type CountFit = GlmFit

/** Poisson regression of counts y with exposures t and features x: log μ = log t + xβ, with the offset log t. */
export function poissonWithExposure(x: number[][], y: readonly number[], t: readonly number[]): CountFit {
  return glmFit({ x, y, offset: t.map((v) => Math.log(v)) }, { family: 'poisson' })
}

/** Poisson regression without exposure. */
export function poissonFit(x: number[][], y: readonly number[]): CountFit {
  return glmFit({ x, y }, { family: 'poisson' })
}

/** The deviance and Pearson goodness-of-fit statistics of a Poisson fit, with their χ²_{n−p} tail probabilities. */
export function poissonGoodnessOfFit(y: readonly number[], mu: readonly number[], p: number) {
  const deviance = item(families.poisson().deviance(y as number[], mu as number[]))
  const pearson = sum(y.map((v, i) => (v - (mu[i] ?? 1)) ** 2 / (mu[i] ?? 1)))
  const df = y.length - p
  return {
    deviance,
    pearson,
    df,
    devianceP: chiSquareTail(deviance, df),
    pearsonP: chiSquareTail(pearson, df),
    dispersion: pearson / df,
  }
}

/** Inputs of {@link exposureStudy}. */
export type ExposureInput = { n: number; seed: number; dependence: number; rateRatio: number }

/** One model's estimate of the rate ratio per unit of x, with its 95% Wald interval. */
export type RateRatio = { label: string; estimate: number; lower: number; upper: number }

/** What {@link exposureStudy} returns. */
export type ExposureResult = {
  /** Binned observed rates Σy / Σt against bin centres. */
  binX: number[]
  binRate: number[]
  ratios: RateRatio[]
  /** The fitted rate curves on GRID: offset model, and the no-exposure model per average policy-year. */
  grid: number[]
  truth: number[]
  offset: number[]
  naive: number[]
  /** The coefficient of log t when it enters as a free feature, with its standard error. */
  logExposureCoef: number
  logExposureSe: number
  fit: ReturnType<typeof poissonGoodnessOfFit>
  meanExposure: number
}

const BASE_RATE = 0.2

/**
 * Policies with a feature x uniform on [0, 1] and an exposure t in policy-years on [0.1, 1] that rises with x
 * (`dependence` > 0) or falls with it (< 0). Claims are Poisson with mean t·0.2·rateRatio^x. Three Poisson
 * regressions are fitted: with the offset log t, without exposure, and with log t as a free feature.
 */
export function exposureStudy(input: ExposureInput): ExposureResult {
  const { n, seed, dependence, rateRatio } = input
  const [k1, k2] = split(keyFromPath(11, seed), 2)
  const xs = flat(uniform(k1, [n]))
  const vs = flat(uniform(k2, [n]))
  const s = Math.abs(dependence)
  const t = xs.map((x, i) => 0.1 + 0.9 * (s * (dependence >= 0 ? x : 1 - x) + (1 - s) * (vs[i] ?? 0)))
  const beta1 = Math.log(rateRatio)
  const mu = xs.map((x, i) => (t[i] ?? 1) * BASE_RATE * Math.exp(beta1 * x))
  const y = flat(poissonEach(mu, (i) => keyFromPath(12, seed, i)))
  const x = xs.map((v) => [v])
  const offset = poissonWithExposure(x, y, t)
  const naive = poissonFit(x, y)
  const free = poissonFit(
    xs.map((v, i) => [v, Math.log(t[i] ?? 1)]),
    y,
  )
  const ratio = (label: string, b: number, se: number): RateRatio => ({
    label,
    estimate: Math.exp(b),
    lower: Math.exp(b - 1.96 * se),
    upper: Math.exp(b + 1.96 * se),
  })
  const bins = 8
  const binX: number[] = []
  const binRate: number[] = []
  for (let b = 0; b < bins; b++) {
    let cy = 0
    let ct = 0
    xs.forEach((v, i) => {
      if (Math.min(bins - 1, Math.floor(v * bins)) === b) {
        cy += y[i] ?? 0
        ct += t[i] ?? 0
      }
    })
    if (ct > 0) {
      binX.push((b + 0.5) / bins)
      binRate.push(cy / ct)
    }
  }
  const grid = Array.from({ length: 41 }, (_, i) => i / 40)
  const meanExposure = sum(t) / n
  return {
    binX,
    binRate,
    ratios: [
      ratio('offset log t', offset.coef[0] ?? 0, offset.se[0] ?? 0),
      ratio('no exposure', naive.coef[0] ?? 0, naive.se[0] ?? 0),
      ratio('log t as a feature', free.coef[0] ?? 0, free.se[0] ?? 0),
    ],
    grid,
    truth: grid.map((g) => BASE_RATE * Math.exp(beta1 * g)),
    offset: grid.map((g) => Math.exp(offset.intercept + (offset.coef[0] ?? 0) * g)),
    naive: grid.map((g) => Math.exp(naive.intercept + (naive.coef[0] ?? 0) * g) / meanExposure),
    logExposureCoef: free.coef[1] ?? 0,
    logExposureSe: free.se[1] ?? 0,
    fit: poissonGoodnessOfFit(y, offset.mu, 2),
    meanExposure,
  }
}

/** Inputs of {@link overdispersionStudy}. */
export type OverdispersionInput = { source: 'bikes' | 'simulated'; alpha: number; n: number; seed: number }

/** What {@link overdispersionStudy} returns. */
export type OverdispersionResult = {
  /** Mean fitted value and mean squared Pearson-scale residual (y − μ)² in each bin of the fitted Poisson means. */
  binMean: number[]
  binVariance: number[]
  /** The three variance functions over a grid of means. */
  grid: number[]
  poissonVar: number[]
  quasiVar: number[]
  nbVar: number[]
  phi: number
  alphaHat: number
  ct: { alpha: number; t: number; p: number }
  /** Likelihood-ratio statistic of NB2 against Poisson and its boundary-corrected p-value. */
  lr: number
  lrP: number
  /** One coefficient under Poisson and NB2, with Poisson, quasi-Poisson and NB2 standard errors. */
  effect: { name: string; poisson: number; nb: number; sePoisson: number; seQuasi: number; seNb: number }
  label: string
}

function bikes(): { x: number[][]; y: number[]; label: string; effect: number; effectName: string } {
  const table = bikeSharingDaily()
  const col = (name: string) => flat((table.columns[name] as { values: Parameters<typeof toFlat>[0] }).values)
  const temp = col('temp')
  const yr = col('yr')
  const work = col('workingday')
  return {
    x: temp.map((v, i) => [v, v * v, yr[i] ?? 0, work[i] ?? 0]),
    y: col('cnt'),
    label: 'daily rentals, 731 days (UCI bike sharing)',
    effect: 2,
    effectName: 'year 2012 vs 2011',
  }
}

/**
 * Overdispersion in count data: fit a Poisson regression, bin the observations by fitted mean, and set the binned
 * squared residuals beside the Poisson, quasi-Poisson and NB2 variance functions; with the Pearson dispersion, the
 * Cameron-Trivedi test and the likelihood-ratio test of NB2 against Poisson.
 */
export function overdispersionStudy(input: OverdispersionInput): OverdispersionResult {
  const data =
    input.source === 'bikes'
      ? bikes()
      : (() => {
          const { data: d } = generate(glmCurve, {
            key: keyFromPath(13, input.seed),
            knobs: { n: input.n, family: 'negativeBinomial', intercept: 0.5, slope: 0.8, dispersion: input.alpha },
          })
          const x = flat(d.x)
          return {
            x: x.map((v) => [v]),
            y: flat(d.y),
            label: `${input.n} counts with mean exp(0.5 + 0.8x) and NB2 dispersion ${input.alpha}`,
            effect: 0,
            effectName: 'slope of x',
          }
        })()
  const { x, y } = data
  const p = x[0]?.length ?? 1
  const pois = poissonFit(x, y)
  const gof = poissonGoodnessOfFit(y, pois.mu, p + 1)
  const nb = negativeBinomialRegression().fit({ x, y })
  const nbSe = nb.exposition.find((e): e is CoefficientTable => e.kind === 'coefficientTable')?.standardErrors ?? []
  const ct = overdispersionTest(y, pois.mu)
  const order = pois.mu.map((m, i) => [m, i] as const).sort((a, b) => a[0] - b[0])
  const bins = 12
  const binMean: number[] = []
  const binVariance: number[] = []
  for (let b = 0; b < bins; b++) {
    const part = order.slice(Math.floor((b * order.length) / bins), Math.floor(((b + 1) * order.length) / bins))
    if (part.length === 0) continue
    binMean.push(sum(part.map(([m]) => m)) / part.length)
    binVariance.push(sum(part.map(([m, i]) => ((y[i] ?? 0) - m) ** 2)) / part.length)
  }
  const lo = Math.min(...pois.mu)
  const hi = Math.max(...pois.mu)
  const grid = Array.from({ length: 50 }, (_, i) => lo * (hi / lo) ** (i / 49))
  return {
    binMean,
    binVariance,
    grid,
    poissonVar: grid,
    quasiVar: grid.map((m) => gof.dispersion * m),
    nbVar: grid.map((m) => m + nb.params.alpha * m * m),
    phi: gof.dispersion,
    alphaHat: nb.params.alpha,
    ct: { alpha: ct.alpha, t: ct.statistic, p: ct.p },
    lr: nb.params.lrPoisson.statistic,
    lrP: nb.params.lrPoisson.p,
    effect: {
      name: data.effectName,
      poisson: pois.coef[data.effect] ?? 0,
      nb: nb.params.coef[data.effect] ?? 0,
      sePoisson: pois.se[data.effect] ?? 0,
      seQuasi: (pois.se[data.effect] ?? 0) * Math.sqrt(gof.dispersion),
      seNb: nbSe[data.effect] ?? 0,
    },
    label: data.label,
  }
}
