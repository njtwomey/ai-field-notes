/**
 * Excess-zero studies for the zero-inflated-and-hurdle-models note, composed from engine calls: zero-inflated Poisson
 * counts from `omai-engine/datasets` (`zeroInflatedCounts`, which keeps each row's structural switch), the engine's
 * zero-inflated and hurdle count regressions (`zeroInflated`, `hurdle` from `omai-engine/linear`), Poisson and
 * negative binomial fits (`counts.ts`), and the count laws of `omai-engine/dists` (`poisson`, `zeroInflatedPoisson`,
 * the NB2 family and `truncated`) for the fitted frequencies.
 */

import { generate } from 'omai-engine/data'
import { zeroInflatedCounts } from 'omai-engine/datasets'
import { families, poisson, zeroInflatedPoisson } from 'omai-engine/dists'
import { truncated } from 'omai-engine/dists/compose'
import { hurdle, zeroInflated } from 'omai-engine/linear'
import { keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { negativeBinomialRegression, poissonFit } from './counts'

const flat = (v: Parameters<typeof toFlat>[0]): number[] => Array.from(toFlat(v))
const sum = (v: readonly number[]) => v.reduce((a, b) => a + b, 0)

export type CountModel = 'poisson' | 'negative-binomial' | 'zero-inflated' | 'hurdle'
export const COUNT_MODELS: readonly CountModel[] = ['poisson', 'negative-binomial', 'zero-inflated', 'hurdle']

/** Inputs of {@link excessZerosStudy}. */
export type ExcessZerosInput = { n: number; inflation: number; seed: number }

/** One fitted model: its expected frequency of each count, its zeros and its fit. */
export type ModelSummary = {
  model: CountModel
  /** Expected number of rows with each count 0 … K, Σ_i P(y_i = k | x_i). */
  expected: number[]
  logLikelihood: number
  parameters: number
  aic: number
}

/** What {@link excessZerosStudy} returns. */
export type ExcessZerosResult = {
  counts: number[]
  observed: number[]
  models: ModelSummary[]
  /** Rows whose zero is structural in the simulation, and all zero rows. */
  structural: number
  zeros: number
  /** The zero-inflated fit's structural-zero probability and count slope, against the truth. */
  piHat: number
  slopeZip: number
  slopePoisson: number
  /** The NB2 dispersion the negative binomial fit needs to absorb the zeros. */
  alphaNb: number
  truth: { inflation: number; slope: number }
}

/**
 * Zero-inflated Poisson counts with log rate 0.8 + 0.7x and a structural-zero probability `inflation`, fitted by
 * Poisson, NB2, zero-inflated Poisson (inflation probability constant, as generated) and hurdle Poisson (the zero
 * part logistic in x, since the share of zeros then depends on x) regressions.
 */
export function excessZerosStudy(input: ExcessZerosInput): ExcessZerosResult {
  const { data, truth } = generate(zeroInflatedCounts, {
    key: keyFromPath(71, input.seed),
    knobs: { n: input.n, inflation: input.inflation },
  })
  const xs = flat(data.x)
  const y = flat(data.y)
  const x = xs.map((v) => [v])
  const K = Math.max(...y) + 1
  const counts = Array.from({ length: K + 1 }, (_, k) => k)
  const observed = counts.map((k) => y.filter((v) => v === k).length)
  const byCount = (pmf: (k: number) => number[]) => counts.map((k) => sum(pmf(k)))
  const summary = (model: CountModel, expected: number[], ll: number, p: number): ModelSummary => ({
    model,
    expected,
    logLikelihood: ll,
    parameters: p,
    aic: 2 * p - 2 * ll,
  })

  const pois = poissonFit(x, y)
  const poisLaw = poisson(pois.mu)
  const nb = negativeBinomialRegression(x, y)
  const nbLaw = families.negativeBinomial(nb.alpha).distribution(nb.mu)
  const zip = zeroInflated({ family: 'poisson', inflation: 'constant' }).fit({ x, y })
  const zipLaw = zeroInflatedPoisson(zip.predictCount(x), zip.predictInflation(x))
  const hp = hurdle({ family: 'poisson', inflation: 'all' }).fit({ x, y })
  const pZero = flat(hp.predictZero(x))
  const positive = truncated(poisson(hp.predictCount(x)), { low: 1 })

  const models = [
    summary(
      'poisson',
      byCount((k) => flat(poisLaw.prob(k))),
      item(families.poisson().logLikelihood(y, pois.mu)),
      2,
    ),
    summary(
      'negative-binomial',
      byCount((k) => flat(nbLaw.prob(k))),
      nb.logLikelihood,
      3,
    ),
    summary(
      'zero-inflated',
      byCount((k) => flat(zipLaw.prob(k))),
      zip.params.logLikelihood,
      3,
    ),
    summary(
      'hurdle',
      byCount((k) => (k === 0 ? pZero : flat(positive.prob(k)).map((q, i) => (1 - (pZero[i] ?? 0)) * q))),
      hp.params.logLikelihood,
      4,
    ),
  ]
  const extra = truth.extra as { inflation: number; slope: number }
  return {
    counts,
    observed,
    models,
    structural: sum(flat(truth.latents?.['structural'] as Parameters<typeof toFlat>[0])),
    zeros: observed[0] ?? 0,
    piHat: 1 / (1 + Math.exp(-zip.params.zeroIntercept)),
    slopeZip: zip.params.coef[0] ?? 0,
    slopePoisson: pois.coef[0] ?? 0,
    alphaNb: nb.alpha,
    truth: { inflation: extra.inflation, slope: extra.slope },
  }
}
