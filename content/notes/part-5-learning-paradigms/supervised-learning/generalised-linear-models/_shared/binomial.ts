/**
 * Binomial-response studies for the binomial-and-probit-regression note, composed from engine calls: the logit, probit
 * and complementary log-log links of `omai-engine/dists/families`, grouped binomial GLM fits by `glmFit` (the engine's
 * IRLS with prior weights = trials), the binomial deviance, the χ² tail of `omai-engine/dists` and seeded binomial
 * draws.
 */

import { binomial, chi2, families } from 'omai-engine/dists'
import type { LinkName } from 'omai-engine/dists/families'
import { keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { glmFit } from './glm'

export type BinaryLink = 'logit' | 'probit' | 'cloglog'
export const BINARY_LINKS: readonly BinaryLink[] = ['logit', 'probit', 'cloglog']

/**
 * Bliss's beetles (1935): flour beetles exposed for five hours to gaseous carbon disulphide at eight doses (log₁₀ of the
 * concentration in mg/l), the number exposed and the number killed at each dose.
 */
export const BLISS = {
  dose: [1.6907, 1.7242, 1.7552, 1.7842, 1.8113, 1.8369, 1.861, 1.8839],
  exposed: [59, 60, 62, 56, 63, 59, 62, 60],
  killed: [6, 13, 18, 28, 52, 53, 61, 60],
}

const inverse = (link: BinaryLink) => {
  const g = families.linkByName(link as LinkName)
  return (eta: readonly number[]) => Array.from(toFlat(g.inverse(eta as number[])))
}

/** The median of each inverse link, F(m) = ½: 0 for the logit and probit, log log 2 for the complementary log-log. */
const MEDIAN: Record<BinaryLink, number> = { logit: 0, probit: 0, cloglog: Math.log(Math.log(2)) }
/** The density of each inverse link at its median: ¼, 1/√(2π), and (log 2)/2. */
const SLOPE: Record<BinaryLink, number> = { logit: 0.25, probit: 1 / Math.sqrt(2 * Math.PI), cloglog: Math.log(2) / 2 }

/**
 * The three inverse links on a common scale: F_link(m + s·η) with m the link's median and s chosen so that every curve
 * passes through ½ at η = 0 with the logistic slope ¼ there. Also returns the smaller tail min(p, 1 − p), computed from
 * the closed form on the side where 1 − p would lose digits.
 */
export function matchedLinks(eta: readonly number[]) {
  return Object.fromEntries(
    BINARY_LINKS.map((link) => {
      const u = eta.map((e) => MEDIAN[link] + (SLOPE.logit / SLOPE[link]) * e)
      const p = inverse(link)(u)
      const upper = link === 'cloglog' ? u.map((v) => Math.exp(-Math.exp(v))) : inverse(link)(u.map((v) => -v)) // logistic and normal are symmetric: 1 − F(u) = F(−u)
      const tail = p.map((v, i) => ((eta[i] ?? 0) <= 0 ? v : (upper[i] ?? 0)))
      return [link, { p, tail }]
    }),
  ) as Record<BinaryLink, { p: number[]; tail: number[] }>
}

/** One link's grouped-binomial fit. */
export type LinkFit = {
  link: BinaryLink
  intercept: number
  slope: number
  se: [number, number]
  deviance: number
  /** P(χ²_{groups − 2} > deviance), the goodness-of-fit p-value of the grouped data. */
  pValue: number
  /** The doses at which the fitted probability is 0.1, 0.5 and 0.9. */
  ld10: number
  ld50: number
  ld90: number
  /** Fitted probabilities on the grid. */
  curve: number[]
  /** Fitted counts at the observed doses. */
  fitted: number[]
}

/** Inputs of {@link doseResponseStudy}. */
export type DoseInput = {
  source: 'bliss' | 'simulated'
  /** The link that generates the simulated counts. */
  truth: BinaryLink
  /** Subjects per dose in the simulation. */
  m: number
  seed: number
}

/** What {@link doseResponseStudy} returns. */
export type DoseResult = {
  dose: number[]
  exposed: number[]
  killed: number[]
  grid: number[]
  fits: LinkFit[]
  /** The generating curve on the grid (simulated data only). */
  truthCurve: number[] | null
}

const GRID = Array.from({ length: 81 }, (_, i) => 1.65 + (0.27 * i) / 80)

/** Fit one link to grouped counts: proportions as the response, trials as the prior weights. */
function fitLink(link: BinaryLink, dose: number[], exposed: number[], killed: number[]): LinkFit {
  const y = killed.map((k, i) => k / (exposed[i] ?? 1))
  const fit = glmFit({ x: dose.map((d) => [d]), y, weights: exposed }, { family: 'binomial', link })
  const slope = fit.coef[0] ?? 0
  const b0 = fit.intercept
  const g = families.linkByName(link as LinkName)
  const at = (p: number) => (item(g.link(p)) - b0) / slope
  const deviance = item(families.binomial(g).deviance(y, fit.mu, exposed))
  return {
    link,
    intercept: b0,
    slope,
    se: [fit.se[1] ?? Number.NaN, fit.se[0] ?? Number.NaN],
    deviance,
    pValue: item(chi2(dose.length - 2).sf(deviance)),
    ld10: at(0.1),
    ld50: at(0.5),
    ld90: at(0.9),
    curve: inverse(link)(GRID.map((d) => b0 + slope * d)),
    fitted: fit.mu.map((m, i) => m * (exposed[i] ?? 1)),
  }
}

/** The coefficients of each link fitted to Bliss's data, which generate the simulated counts. */
const TRUE_COEF: Record<BinaryLink, [number, number]> = {
  logit: [-60.717, 34.27],
  probit: [-34.935, 19.728],
  cloglog: [-39.572, 22.041],
}

/**
 * Bliss's beetle data, or counts simulated at Bliss's eight doses from a chosen link, fitted with the logit, probit and
 * complementary log-log links.
 */
export function doseResponseStudy(input: DoseInput): DoseResult {
  const dose = [...BLISS.dose]
  let exposed = [...BLISS.exposed]
  let killed = [...BLISS.killed]
  let truthCurve: number[] | null = null
  if (input.source === 'simulated') {
    const [b0, b1] = TRUE_COEF[input.truth]
    const p = inverse(input.truth)(dose.map((d) => b0 + b1 * d))
    exposed = dose.map(() => input.m)
    killed = Array.from(toFlat(binomial(input.m, p).sample(keyFromPath(81, input.seed))))
    truthCurve = inverse(input.truth)(GRID.map((d) => b0 + b1 * d))
  }
  return {
    dose,
    exposed,
    killed,
    grid: GRID,
    fits: BINARY_LINKS.map((l) => fitLink(l, dose, exposed, killed)),
    truthCurve,
  }
}
