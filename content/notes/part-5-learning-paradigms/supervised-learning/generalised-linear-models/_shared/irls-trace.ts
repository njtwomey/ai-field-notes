/**
 * The IRLS walk-through of the iteratively-reweighted-least-squares note: a small binary data set, the deviance over a
 * grid of (β₀, β₁), and the engine's IRLS iterates from a chosen start with the working weights and responses of each
 * step (`families` weights and links from `omai-engine/dists`).
 */

import { families } from 'omai-engine/dists'
import type { LinkName } from 'omai-engine/dists/families'
import { toFlat } from 'omai-engine/tensor'
import { devianceOf, irls } from './glm'

/** The worked example: five doses and their binary outcomes, not separable. */
export const OVERLAP = { x: [-2, -1, 0, 1, 2], y: [0, 1, 0, 1, 1] }
/** The same doses with outcomes a threshold between 0 and 1 separates: the maximum-likelihood estimate does not exist. */
export const SEPARABLE = { x: [-2, -1, 0, 1, 2], y: [0, 0, 0, 1, 1] }

/** One step of the walk: coefficients, deviance, and the weights and working responses that produced the next step. */
export type TraceStep = {
  beta: [number, number]
  deviance: number
  mu: number[]
  weights: number[]
  working: number[]
}

/** The engine's IRLS iterates for a binary data set and link from `start`, with each step's weights and working response. */
export function irlsTrace(
  data: { x: readonly number[]; y: readonly number[] },
  link: LinkName,
  start: [number, number],
  maxIter = 12,
): { steps: TraceStep[]; converged: boolean } {
  const fit = irls(data.x, data.y, 'binomial', link, { start, maxIter })
  const g = families.linkByName(link)
  const fam = families.binomial(g)
  const steps = fit.iterates.map((it): TraceStep => {
    const eta = data.x.map((v) => it.beta[0] + it.beta[1] * v)
    const mu = Array.from(toFlat(g.inverse(eta)))
    const weights = Array.from(toFlat(fam.irlsWeights(mu, g)))
    const dEta = Array.from(toFlat(g.derivative(mu)))
    const working = eta.map((e, i) => e + ((data.y[i] ?? 0) - (mu[i] ?? 0)) * (dEta[i] ?? 0))
    return { beta: it.beta, deviance: it.deviance, mu, weights, working }
  })
  return { steps, converged: fit.converged }
}

/** The deviance on a grid of (β₀, β₁): rows run over β₁ (bottom-up), columns over β₀. */
export function devianceSurface(
  data: { x: readonly number[]; y: readonly number[] },
  link: LinkName,
  b0: readonly number[],
  b1: readonly number[],
): number[][] {
  const g = families.linkByName(link)
  return b1.map((s) =>
    b0.map((c) => devianceOf('binomial', link, data.y, Array.from(toFlat(g.inverse(data.x.map((v) => c + s * v)))))),
  )
}
