/**
 * Generalised linear models with one feature for the figures in this category, computed on the engine's GLM core: the
 * exponential-dispersion families and links of `omai-engine/dists/families`, and iteratively reweighted least squares
 * from `omai-engine/linear` (`fitLinear` with the `irls` solver records every iterate).
 */

import { families } from 'omai-engine/dists'
import type { DispersionFamily, Link, LinkName } from 'omai-engine/dists/families'
import {
  designOf,
  designPredictor,
  familyOf,
  fitLinear,
  glmCovariance,
  linearModelDefaults,
  type FamilyName as EngineFamily,
  type LinearModelHyper,
} from 'omai-engine/linear'
import { keyFromPath, split, uniform } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

export type FamilyName = 'gaussian' | 'poisson' | 'binomial' | 'gamma'
export type { LinkName }

export type FamilySpec = {
  label: string
  /** The engine's name of the family in `linearModel`. */
  engine: EngineFamily
  /** The engine family with a given link. */
  make: (link: Link) => DispersionFamily
  canonical: LinkName
  links: readonly LinkName[]
  /** The dispersion φ of the simulated data. */
  phi: number
}

export const FAMILIES: Record<FamilyName, FamilySpec> = {
  gaussian: {
    label: 'Gaussian',
    engine: 'gaussian',
    make: (l) => families.gaussian(l),
    canonical: 'identity',
    links: ['identity', 'log'],
    phi: 0.49,
  },
  poisson: {
    label: 'Poisson',
    engine: 'poisson',
    make: (l) => families.poisson(l),
    canonical: 'log',
    links: ['log', 'identity', 'sqrt'],
    phi: 1,
  },
  binomial: {
    label: 'Bernoulli',
    engine: 'binomial',
    make: (l) => families.binomial(l),
    canonical: 'logit',
    links: ['logit', 'probit', 'cloglog'],
    phi: 1,
  },
  gamma: {
    label: 'gamma',
    engine: 'gamma',
    make: (l) => families.gamma(l),
    canonical: 'inverse',
    links: ['inverse', 'log', 'identity'],
    phi: 0.5,
  },
}

/** The engine link of a name. */
export const linkOf = (name: LinkName): Link => families.linkByName(name)

/** The inverse link as a number function. */
export function inverseLink(name: LinkName): (eta: number) => number {
  const link = linkOf(name)
  return (eta) => item(link.inverse(eta))
}

/** A fitted GLM: coefficients, means, working weights and Wald standard errors. */
export type GlmFit = {
  coef: number[]
  intercept: number
  /** Linear predictor and mean of each row. */
  eta: number[]
  mu: number[]
  /** The IRLS working weights at the solution (prior weights included). */
  workingWeights: number[]
  /** The dispersion φ the engine estimated (1 for Poisson and binomial). */
  scale: number
  /** Standard errors of [coef..., intercept], √(φ (XᵀWX)⁻¹) on the diagonal. */
  se: number[]
  converged: boolean
}

/**
 * Fit a GLM with the engine's penalised GLM core (`fitLinear`), with an optional known offset added to the linear
 * predictor (`eta` and `mu` include it), and add the Wald standard errors from
 * `glmCovariance` at the solution, which the engine's coefficient table leaves out for weighted fits.
 */
export function glmFit(
  data: { x: number[][]; y: readonly number[]; weights?: readonly number[]; offset?: readonly number[] },
  hyper: Partial<LinearModelHyper>,
  options: { start?: { coef: number[]; intercept: number } } = {},
): GlmFit {
  const learn = {
    x: data.x,
    y: data.y as number[],
    ...(data.weights ? { weights: data.weights as number[] } : {}),
    ...(data.offset ? { offset: data.offset as number[] } : {}),
  }
  const h = linearModelDefaults({ alpha: 0, ...hyper })
  const fit = fitLinear(learn, h, options.start ? { start: options.start } : {}, 'glmFit')
  const design = designOf(learn, 'glmFit', { offset: true })
  const { family, link } = familyOf(h)
  const etaArr = designPredictor(design, fit.solution.coef, fit.solution.intercept)
  const eta = Array.from(etaArr)
  const mu = Array.from(toFlat(link.inverse(etaArr)))
  const workingWeights = Array.from(toFlat(family.irlsWeights(mu, link, design.w)))
  const cov = glmCovariance(design, workingWeights, fit.params.scale, h.fitIntercept)
  const p = fit.solution.coef.length + (h.fitIntercept ? 1 : 0)
  return {
    coef: Array.from(fit.solution.coef),
    intercept: fit.solution.intercept,
    eta,
    mu,
    workingWeights,
    scale: fit.params.scale,
    se: Array.from({ length: p }, (_, j) => Math.sqrt(cov[j * p + j] ?? Number.NaN)),
    converged: fit.solution.converged,
  }
}

export type Iterate = { beta: [number, number]; deviance: number }

export type IrlsResult = { iterates: Iterate[]; converged: boolean }

/** The deviance of means mu for responses y under a family and link. */
export function devianceOf(family: FamilyName, link: LinkName, y: readonly number[], mu: readonly number[]): number {
  return item(FAMILIES[family].make(linkOf(link)).deviance(y as number[], mu as number[]))
}

/**
 * Fit η = β₀ + β₁x by the engine's IRLS, starting from the constant fit μ = ȳ (valid for every family and link) or
 * from `start` = [β₀, β₁]. The engine halves a step while the deviance rises. Returns every iterate, the start first.
 */
export function irls(
  x: readonly number[],
  y: readonly number[],
  family: FamilyName,
  link: LinkName,
  options: { start?: [number, number]; maxIter?: number } = {},
): IrlsResult {
  const ybar = y.reduce((a, b) => a + b, 0) / y.length
  const g = linkOf(link)
  const start = options.start ?? [item(g.link(ybar)), 0]
  const hyper = linearModelDefaults({
    family: FAMILIES[family].engine,
    link,
    alpha: 0,
    solver: 'irls',
    maxIter: options.maxIter ?? 25,
    tol: 1e-10,
  })
  const fit = fitLinear(
    { x: x.map((v) => [v]), y: y as number[] },
    hyper,
    { start: { coef: [start[1]], intercept: start[0] } },
    'irls',
  )
  const inv = inverseLink(link)
  const iterates = (fit.solution.path ?? []).map((p): Iterate => {
    const beta: [number, number] = [p.intercept, p.coef[0] ?? 0]
    const mu = x.map((v) => inv(beta[0] + beta[1] * v))
    return { beta, deviance: devianceOf(family, link, y, mu) }
  })
  // End the walk before the first iterate whose deviance changed by less than 1e-8 (relative): it repeats the last.
  const stop = iterates.findIndex(
    (it, i) => i > 0 && Math.abs(it.deviance - (iterates[i - 1]?.deviance ?? 0)) < 1e-8 * (Math.abs(it.deviance) + 0.1),
  )
  return stop < 0 ? { iterates, converged: false } : { iterates: iterates.slice(0, stop), converged: true }
}

/**
 * Seeded data from each family's true model on x ∈ [−2, 2]: x uniform, y drawn by the engine from the family's
 * distribution with the true mean (Gaussian noise sd 0.7, gamma shape 2).
 */
export function simulate(
  family: FamilyName,
  n: number,
  seed: number,
): { x: number[]; y: number[]; truth: (x: number) => number } {
  const truth: Record<FamilyName, (x: number) => number> = {
    gaussian: (x) => 1 + 0.8 * x,
    poisson: (x) => Math.exp(0.5 + 0.6 * x),
    binomial: (x) => 1 / (1 + Math.exp(-(0.3 + 1.5 * x))),
    gamma: (x) => Math.exp(0.8 + 0.5 * x),
  }
  const f = truth[family]
  const [kx, ky] = split(keyFromPath(0, seed), 2)
  const x = Array.from(toFlat(uniform(kx, [n], { low: -2, high: 2 })))
  const spec = FAMILIES[family]
  const dist = spec.make(linkOf(spec.canonical)).distribution(x.map(f), spec.phi)
  const y = Array.from(toFlat(dist.sample(ky)))
  return { x, y, truth: f }
}

/** The six response families of the link explorer. */
export type ResponseFamily = 'gaussian' | 'bernoulli' | 'poisson' | 'negative-binomial' | 'gamma' | 'inverse-gaussian'

export type ResponseSpec = {
  label: string
  discrete: boolean
  /** Whether the mean must be positive (else any real for the Gaussian, (0, 1) for the Bernoulli). */
  positive: boolean
  canonical: LinkName
  links: readonly LinkName[]
  /** The family's free parameter beyond the mean: σ² (Gaussian), α (negative binomial) or φ, with its default. */
  dispersion?: { label: string; value: number; min: number; max: number }
  make: (link: Link, d: number) => DispersionFamily
  /** The φ handed to the family for a dispersion value d. */
  phi: (d: number) => number
  /** The variance function as text. */
  variance: string
}

export const RESPONSE_FAMILIES: Record<ResponseFamily, ResponseSpec> = {
  gaussian: {
    label: 'Gaussian',
    discrete: false,
    positive: false,
    canonical: 'identity',
    links: ['identity', 'log'],
    dispersion: { label: 'variance σ²', value: 1, min: 0.05, max: 4 },
    make: (l) => families.gaussian(l),
    phi: (d) => d,
    variance: '1',
  },
  bernoulli: {
    label: 'Bernoulli',
    discrete: true,
    positive: false,
    canonical: 'logit',
    links: ['logit', 'probit', 'cloglog', 'cauchit'],
    make: (l) => families.binomial(l),
    phi: () => 1,
    variance: 'μ(1 − μ)',
  },
  poisson: {
    label: 'Poisson',
    discrete: true,
    positive: true,
    canonical: 'log',
    links: ['log', 'sqrt', 'identity'],
    make: (l) => families.poisson(l),
    phi: () => 1,
    variance: 'μ',
  },
  'negative-binomial': {
    label: 'negative binomial',
    discrete: true,
    positive: true,
    canonical: 'log',
    links: ['log', 'sqrt', 'identity'],
    dispersion: { label: 'dispersion α', value: 0.5, min: 0.01, max: 3 },
    make: (l, d) => families.negativeBinomial(d, l),
    phi: () => 1,
    variance: 'μ + αμ²',
  },
  gamma: {
    label: 'gamma',
    discrete: false,
    positive: true,
    canonical: 'inverse',
    links: ['log', 'inverse', 'identity'],
    dispersion: { label: 'dispersion φ', value: 0.25, min: 0.02, max: 2 },
    make: (l) => families.gamma(l),
    phi: (d) => d,
    variance: 'μ²',
  },
  'inverse-gaussian': {
    label: 'inverse Gaussian',
    discrete: false,
    positive: true,
    canonical: 'inverseSquared',
    links: ['log', 'inverseSquared', 'inverse'],
    dispersion: { label: 'dispersion φ', value: 0.1, min: 0.01, max: 1 },
    make: (l) => families.inverseGaussian(l),
    phi: (d) => d,
    variance: 'μ³',
  },
}

/** Whether a mean lies in a response family's mean space. */
function validMean(spec: ResponseSpec, mu: number): boolean {
  if (!Number.isFinite(mu)) return false
  if (spec.positive) return mu > 0
  return spec.discrete ? mu > 0 && mu < 1 : true
}

/**
 * The mean curve μ = g⁻¹(η) of a family and link over a grid of linear predictors, with the band μ ± 2 sd(y) from
 * the family's variance function; NaN where the link leaves the family's mean space.
 */
export function meanCurve(family: ResponseFamily, link: LinkName, d: number, eta: readonly number[]) {
  const spec = RESPONSE_FAMILIES[family]
  const g = linkOf(link)
  const fam = spec.make(g, d)
  // The engine's links clip at the edges of their domain, so a raw reciprocal marks where η leaves it.
  const raw = (e: number) =>
    link === 'inverse'
      ? 1 / e
      : link === 'inverseSquared'
        ? e > 0
          ? 1 / Math.sqrt(e)
          : Number.NaN
        : link === 'sqrt' && e < 0
          ? Number.NaN
          : item(g.inverse(e))
  const mu = eta.map((e) => {
    const m = raw(e)
    return validMean(spec, m) ? m : Number.NaN
  })
  const sd = mu.map((m) => (Number.isNaN(m) ? Number.NaN : Math.sqrt(spec.phi(d) * item(fam.variance(m)))))
  return { mu, lower: mu.map((m, i) => m - 2 * (sd[i] ?? 0)), upper: mu.map((m, i) => m + 2 * (sd[i] ?? 0)) }
}

/** The law of y at one linear predictor: its mean, variance, IRLS weight and probabilities or density on a grid. */
export function responseAt(family: ResponseFamily, link: LinkName, d: number, eta: number) {
  const spec = RESPONSE_FAMILIES[family]
  const g = linkOf(link)
  const fam = spec.make(g, d)
  const mu = meanCurve(family, link, d, [eta]).mu[0] ?? Number.NaN
  if (Number.isNaN(mu)) return undefined
  const phi = spec.phi(d)
  const v = item(fam.variance(mu))
  const sd = Math.sqrt(phi * v)
  const law = fam.distribution(mu, phi)
  const dmu = item(g.inverseDerivative(eta))
  const support = spec.discrete
    ? family === 'bernoulli'
      ? [0, 1]
      : Array.from({ length: Math.max(6, Math.ceil(mu + 4 * sd) + 1) }, (_, k) => k)
    : Array.from({ length: 121 }, (_, i) => {
        const lo = spec.positive ? 0 : mu - 4 * sd
        const hi = mu + 4 * sd
        return lo + ((hi - lo) * (i + 0.5)) / 121
      })
  return {
    mu,
    variance: phi * v,
    dmu,
    weight: item(fam.irlsWeights(mu, g)),
    support,
    probability: Array.from(toFlat(law.prob(support))),
  }
}
