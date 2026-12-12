/**
 * GLM residuals and influence for the deviance-and-diagnostics note, composed from engine calls: fits by `glmFit`
 * (the engine's IRLS), deviance residuals and distributions from `omai-engine/dists` families, leverages of the
 * weighted design by `leverage` (`omai-engine/linear`), and normal quantiles by `ndtri`. The randomised quantile
 * residual and the GLM Cook's distance stand in for a missing engine `glmResiduals` (OMAI_ENGINE_GAPS.md).
 */

import { families } from 'omai-engine/dists'
import type { DispersionFamily } from 'omai-engine/dists/families'
import { leverage } from 'omai-engine/linear'
import { ndtri } from 'omai-engine/numerics/special'
import { keyFromPath, split, uniform } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { glmFit, type GlmFit } from './glm'

const flat = (v: Parameters<typeof toFlat>[0]): number[] => Array.from(toFlat(v))

export type DiagnosticFamily = 'poisson' | 'binomial' | 'gamma'
export type Truth = 'correct' | 'curvature' | 'variance'
export type ResidualKind = 'response' | 'pearson' | 'deviance' | 'quantile'

/** The engine family of each case, all with the log link except the binomial (logit). */
const FAMILY: Record<DiagnosticFamily, () => DispersionFamily> = {
  poisson: () => families.poisson(),
  binomial: () => families.binomial(),
  gamma: () => families.gamma(families.log()),
}

/** The four residuals of a fitted GLM; the quantile residual draws one uniform per discrete response. */
export function glmResiduals(
  family: DiagnosticFamily,
  y: readonly number[],
  mu: readonly number[],
  phi: number,
  kind: ResidualKind,
  seed: number,
): number[] {
  const fam = FAMILY[family]()
  if (kind === 'response') return y.map((v, i) => v - (mu[i] ?? 0))
  if (kind === 'pearson') {
    const v = flat(fam.variance(mu as number[]))
    return y.map((yi, i) => (yi - (mu[i] ?? 0)) / Math.sqrt(phi * (v[i] ?? 1)))
  }
  if (kind === 'deviance')
    return flat(fam.devianceResiduals(y as number[], mu as number[])).map((r) => r / Math.sqrt(phi))
  // Randomised quantile residuals: u = F(y) for a continuous law; u uniform on [F(y−1), F(y)] for counts.
  const law = fam.distribution(mu as number[], phi)
  const upper = flat(law.cdf(y as number[]))
  const u =
    family === 'gamma'
      ? upper
      : (() => {
          const lower = flat(law.cdf(y.map((v) => v - 1)))
          const draws = flat(uniform(keyFromPath(31, seed), [y.length]))
          return upper.map((hi, i) => (lower[i] ?? 0) + (draws[i] ?? 0.5) * (hi - (lower[i] ?? 0)))
        })()
  return u.map((p) => item(ndtri(Math.min(1 - 1e-12, Math.max(1e-12, p)))))
}

/**
 * Leverage and Cook's distance of a GLM fit: h is the diagonal of the hat matrix of the weighted design W^(1/2) X
 * (engine `leverage` with the IRLS weights), and D_i = r_P,i² h_i / (p φ (1 − h_i)²) with r_P the Pearson residual.
 */
export function glmInfluence(x: number[][], fit: GlmFit, pearson: readonly number[]) {
  const h = leverage(x, { weights: fit.workingWeights })
  const p = (x[0]?.length ?? 0) + 1
  const cooks = h.map((hi, i) => ((pearson[i] ?? 0) ** 2 * hi) / (p * (1 - hi) ** 2))
  return { leverage: h, cooks }
}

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
  const design = x.map((v) => [v])
  const fit = glmFit(
    { x: design, y },
    input.family === 'gamma' ? { family: 'gamma', link: 'log' } : { family: input.family },
  )
  const phi = fit.scale
  const kinds: ResidualKind[] = ['response', 'pearson', 'deviance', 'quantile']
  const residuals = Object.fromEntries(
    kinds.map((k) => [k, glmResiduals(input.family, y, fit.mu, phi, k, input.seed)]),
  ) as Record<ResidualKind, number[]>
  const infl = glmInfluence(design, fit, residuals.pearson)
  const fam = FAMILY[input.family]()
  return {
    x,
    y,
    eta: fit.eta,
    mu: fit.mu,
    phi,
    coef: [fit.intercept, fit.coef[0] ?? 0],
    residuals,
    leverage: infl.leverage,
    cooks: infl.cooks,
    deviance: item(fam.deviance(y, fit.mu)),
    pearson: residuals.pearson.reduce((a, r) => a + r * r, 0) * phi,
  }
}

/** Normal quantile-plot coordinates of residuals: sorted residuals against Φ⁻¹((i − ½)/n). */
export function normalQuantiles(r: readonly number[]): { theoretical: number[]; sample: number[] } {
  const sample = [...r].sort((a, b) => a - b)
  const n = sample.length
  return { theoretical: sample.map((_, i) => item(ndtri((i + 0.5) / n))), sample }
}
