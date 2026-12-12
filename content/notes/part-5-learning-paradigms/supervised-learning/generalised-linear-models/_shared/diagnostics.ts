/**
 * GLM residuals and influence for the deviance-and-diagnostics note, all engine calls: fits by `linearModel` (IRLS),
 * the four residuals by `glmResiduals`, leverage and Cook's distance by `glmInfluence`, the simulated laws from the
 * `omai-engine/dists` families, and normal quantiles by `ndtri`.
 */

import { families } from 'omai-engine/dists'
import { glmInfluence, glmResiduals, linearModel } from 'omai-engine/linear'
import { ndtri } from 'omai-engine/numerics/special'
import { keyFromPath, split, uniform } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

const flat = (v: Parameters<typeof toFlat>[0]): number[] => Array.from(toFlat(v))

export type DiagnosticFamily = 'poisson' | 'binomial' | 'gamma'
export type Truth = 'correct' | 'curvature' | 'variance'
export type ResidualKind = 'response' | 'pearson' | 'deviance' | 'quantile'

/** Inputs of {@link diagnosticsStudy}. */
export type DiagnosticsInput = {
  family: DiagnosticFamily
  truth: Truth
  n: number
  seed: number
  /** The draggable observation (x, y), added to the simulated data. */
  moved: [number, number]
}

const ETA = (x: number, truth: Truth) => 0.3 + 0.7 * x + (truth === 'curvature' ? 0.45 * x * x : 0)

/**
 * Simulated responses on x ∈ [−2, 2] from the family, from a curved mean, or from the wrong law: negative binomial
 * counts for a Poisson fit, inverse Gaussian responses for a gamma fit, and complementary log-log probabilities for a
 * logistic fit (a Bernoulli response has no variance to get wrong).
 */
export function simulateDiagnostics(input: Omit<DiagnosticsInput, 'moved'>): { x: number[]; y: number[] } {
  const { family, truth, n, seed } = input
  const [kx, ky] = split(keyFromPath(32, seed), 2)
  const x = flat(uniform(kx, [n], { low: -2, high: 2 }))
  const eta = x.map((v) => ETA(v, truth))
  const wrong = truth === 'variance'
  const law =
    family === 'binomial'
      ? families.binomial().distribution(flat((wrong ? families.cloglog() : families.logit()).inverse(eta)))
      : family === 'poisson'
        ? (wrong ? families.negativeBinomial(0.6) : families.poisson()).distribution(eta.map(Math.exp))
        : wrong
          ? families.inverseGaussian(families.log()).distribution(eta.map(Math.exp), 0.4)
          : families.gamma(families.log()).distribution(eta.map(Math.exp), 0.25)
  return { x, y: flat(law.sample(ky)) }
}

/** What {@link diagnosticsStudy} returns: the fit, its residuals of every kind and its influence measures. */
export type DiagnosticsResult = {
  x: number[]
  y: number[]
  eta: number[]
  mu: number[]
  phi: number
  coef: [number, number]
  residuals: Record<ResidualKind, number[]>
  leverage: number[]
  cooks: number[]
  deviance: number
  pearson: number
}

/** Fit the GLM (with the log or logit link) to the simulated data plus the moved point, and diagnose it. */
export function diagnosticsStudy(
  data: { x: readonly number[]; y: readonly number[] },
  input: DiagnosticsInput,
): DiagnosticsResult {
  const x = [...data.x, input.moved[0]]
  const y = [...data.y, input.moved[1]]
  const learn = { x: x.map((v) => [v]), y }
  const fit = linearModel(
    input.family === 'gamma' ? { family: 'gamma', link: 'log', alpha: 0 } : { family: input.family, alpha: 0 },
  ).fit(learn)
  const phi = fit.params.scale
  const mu = flat(fit.predict(learn.x))
  const kinds: ResidualKind[] = ['response', 'pearson', 'deviance', 'quantile']
  const residuals = Object.fromEntries(
    kinds.map((kind) => [kind, flat(glmResiduals(fit, learn, { kind, key: keyFromPath(31, input.seed) }))]),
  ) as Record<ResidualKind, number[]>
  const infl = glmInfluence(fit, learn)
  return {
    x,
    y,
    eta: flat(fit.decisionFunction(learn.x)),
    mu,
    phi,
    coef: [fit.params.intercept, fit.params.coef[0] ?? 0],
    residuals,
    leverage: flat(infl.leverage),
    cooks: flat(infl.cooks),
    deviance: item(fit.family.deviance(y, mu)),
    pearson: residuals.pearson.reduce((a, r) => a + r * r, 0) * phi,
  }
}

/** Normal quantile-plot coordinates of residuals: sorted residuals against Φ⁻¹((i − ½)/n). */
export function normalQuantiles(r: readonly number[]): { theoretical: number[]; sample: number[] } {
  const sample = [...r].sort((a, b) => a - b)
  const n = sample.length
  return { theoretical: sample.map((_, i) => item(ndtri((i + 0.5) / n))), sample }
}
