/**
 * Tweedie studies for the gamma-and-tweedie-regression note, composed from engine calls: the compound Poisson-gamma law
 * (`families.tweedieDistribution`), Tweedie, Poisson and gamma GLM fits (`fitLinear` through `glmFit`), the Tweedie
 * log-likelihood by Dunn and Smyth's series (`families.tweedie(p).logLikelihood`) and seeded draws from
 * `omai-engine/random`.
 */

import { families } from 'omai-engine/dists'
import { gammaVariates, keyFromPath, poissonEach, split, uniform } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'
import { glmFit } from './glm'

const flat = (v: Parameters<typeof toFlat>[0]): number[] => Array.from(toFlat(v))
const sum = (v: readonly number[]) => v.reduce((a, b) => a + b, 0)

/** The compound Poisson-gamma parameters of a Tweedie law with mean μ, dispersion φ and power 1 < p < 2. */
export function compoundParameters(mu: number, phi: number, p: number) {
  return {
    /** Expected number of gamma summands, λ = μ^(2−p) / (φ (2 − p)). */
    lambda: mu ** (2 - p) / (phi * (2 - p)),
    /** Gamma shape a = (2 − p) / (p − 1). */
    shape: (2 - p) / (p - 1),
    /** Gamma scale s = φ (p − 1) μ^(p−1). */
    scale: phi * (p - 1) * mu ** (p - 1),
  }
}

/** The law of a Tweedie response: the atom P(Y = 0) and the density above zero on a grid. */
export function tweedieLaw(mu: number, phi: number, p: number, grid: readonly number[]) {
  const law = families.tweedieDistribution(mu, phi, p)
  return {
    atom: item(law.prob(0)),
    density: flat(law.prob(grid as number[])),
  }
}

/** Inputs of {@link purePremiumStudy}. */
export type PremiumInput = { n: number; seed: number; severityShape: number }

/** What {@link purePremiumStudy} returns. */
export type PremiumResult = {
  grid: number[]
  truth: number[]
  tweedie: number[]
  twoPart: number[]
  binX: number[]
  binLoss: number[]
  /** Power grid and the profile log-likelihood of each power (dispersion by Pearson). */
  powers: number[]
  profile: number[]
  power: number
  phi: number
  zeroShare: number
  /** Effects per unit of x: frequency, severity and pure premium (two-part product and Tweedie). */
  frequencyRatio: number
  severityRatio: number
  tweedieRatio: number
  /** The power implied by the true claim-size shape, (a + 2)/(a + 1). */
  impliedPower: number
}

const FREQ = { b0: Math.log(0.2), b1: 0.9 }
const SEV = { b0: Math.log(1500), b1: -0.3 }

/**
 * A motor portfolio: a rating factor x uniform on [0, 1] (driver youth), exposure t uniform on [0.2, 1] years, claim
 * counts Poisson(t·0.2·e^(0.9x)) and gamma claim sizes with mean 1500·e^(−0.3x) and shape `severityShape`. Fits the
 * pure premium (loss per policy-year) by a Tweedie GLM on loss/t with weights t, the power chosen on a grid by profile
 * likelihood, and by the product of a Poisson frequency model and a gamma severity model.
 */
export function purePremiumStudy(input: PremiumInput, progress: (f: number) => void = () => {}): PremiumResult {
  const { n, seed, severityShape } = input
  const [kx, kt] = split(keyFromPath(21, seed), 2)
  const xs = flat(uniform(kx, [n]))
  const t = flat(uniform(kt, [n], { low: 0.2, high: 1 }))
  const freq = xs.map((x) => Math.exp(FREQ.b0 + FREQ.b1 * x))
  const sev = xs.map((x) => Math.exp(SEV.b0 + SEV.b1 * x))
  const counts = flat(
    poissonEach(
      freq.map((f, i) => f * (t[i] ?? 1)),
      (i) => keyFromPath(22, seed, i),
    ),
  )
  // The total of c claims of gamma shape a and mean m is gamma with shape c·a and mean c·m: one draw per policy.
  const totals = gammaVariates(
    keyFromPath(23, seed),
    counts.map((c) => Math.max(c, 1) * severityShape),
  )
  const loss = counts.map((c, i) => (c === 0 ? 0 : ((totals[i] ?? 0) * (sev[i] ?? 1)) / severityShape))
  const x = xs.map((v) => [v])
  const rate = loss.map((l, i) => l / (t[i] ?? 1))
  // Tweedie GLM over a grid of powers: Pearson dispersion, then the exact log-likelihood.
  const powers = [1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]
  const fits = powers.map((p, j) => {
    const fit = glmFit({ x, y: rate, weights: t }, { family: 'tweedie', power: p })
    const pearson = sum(rate.map((r, i) => ((t[i] ?? 1) * (r - (fit.mu[i] ?? 1)) ** 2) / (fit.mu[i] ?? 1) ** p))
    const phi = pearson / (n - 2)
    const ll = item(families.tweedie(p).logLikelihood(rate, fit.mu, phi, t))
    progress((j + 1) / (powers.length + 1))
    return { fit, phi, ll }
  })
  const best = fits.reduce((a, b) => (b.ll > a.ll ? b : a))
  const bestIndex = fits.indexOf(best)
  // Two-part model: Poisson frequency with exposure, gamma severity on mean claim size weighted by the claim count.
  const freqFit = glmFit({ x, y: counts.map((c, i) => c / (t[i] ?? 1)), weights: t }, { family: 'poisson' })
  const claimants = counts.map((c, i) => [c, i] as const).filter(([c]) => c > 0)
  const sevFit = glmFit(
    {
      x: claimants.map(([, i]) => [xs[i] ?? 0]),
      y: claimants.map(([c, i]) => (loss[i] ?? 0) / c),
      weights: claimants.map(([c]) => c),
    },
    { family: 'gamma', link: 'log' },
  )
  progress(1)
  const grid = Array.from({ length: 41 }, (_, i) => i / 40)
  const lin = (f: { intercept: number; coef: number[] }, g: number) => Math.exp(f.intercept + (f.coef[0] ?? 0) * g)
  const bins = 8
  const binX: number[] = []
  const binLoss: number[] = []
  for (let b = 0; b < bins; b++) {
    let cl = 0
    let ct = 0
    xs.forEach((v, i) => {
      if (Math.min(bins - 1, Math.floor(v * bins)) === b) {
        cl += loss[i] ?? 0
        ct += t[i] ?? 0
      }
    })
    if (ct > 0) {
      binX.push((b + 0.5) / bins)
      binLoss.push(cl / ct)
    }
  }
  return {
    grid,
    truth: grid.map((g) => Math.exp(FREQ.b0 + SEV.b0 + (FREQ.b1 + SEV.b1) * g)),
    tweedie: grid.map((g) => lin(best.fit, g)),
    twoPart: grid.map((g) => lin(freqFit, g) * lin(sevFit, g)),
    binX,
    binLoss,
    powers,
    profile: fits.map((f) => f.ll),
    power: powers[bestIndex] ?? 1.5,
    phi: best.phi,
    zeroShare: counts.filter((c) => c === 0).length / n,
    frequencyRatio: Math.exp(freqFit.coef[0] ?? 0),
    severityRatio: Math.exp(sevFit.coef[0] ?? 0),
    tweedieRatio: Math.exp(best.fit.coef[0] ?? 0),
    impliedPower: (severityShape + 2) / (severityShape + 1),
  }
}
