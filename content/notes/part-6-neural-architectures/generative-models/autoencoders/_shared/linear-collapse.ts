/**
 * Posterior collapse in a linear VAE, in closed form, for the figures of posterior-collapse. A linear Gaussian decoder
 * with fixed noise variance σ² and the KL weight β turn the ELBO, dimension by dimension along the principal axes of the
 * data, into a rate-distortion problem: a latent dimension that carries I nats about a principal variance λ leaves the
 * squared error λ e^{−2I}, and the optimum is reverse water-filling at the level βσ² (omai-engine's
 * `reverseWaterFilling`). Free bits τ raise each dimension's rate to at least τ.
 */
import { reverseWaterFilling } from 'omai-engine/information'

/** The optimum of a linear VAE, per latent dimension. */
export interface LinearCollapse {
  /** The water level βσ²: a dimension is active only when its variance exceeds it. */
  readonly level: number
  /** Nats carried by each latent dimension (its KL to the prior). */
  readonly rates: number[]
  /** Squared error left along each principal axis. */
  readonly errors: number[]
  /** Dimensions with a positive rate at the plain optimum. */
  readonly active: number
  /** −E log p(x | z) up to a constant: the summed error over 2σ². */
  readonly distortion: number
  /** Σ_j KL_j. */
  readonly rate: number
}

/**
 * The per-dimension optimum of a linear VAE with fixed decoder noise.
 *
 * @param variances - The principal variances of the data, one per latent dimension.
 * @param options - The decoder noise variance σ², the KL weight β and the free bits τ (nats per dimension).
 * @returns Rates, errors and the ELBO's two terms.
 */
export function linearCollapse(
  variances: readonly number[],
  options: { readonly noiseVariance: number; readonly beta: number; readonly freeBits: number },
): LinearCollapse {
  const level = options.beta * options.noiseVariance
  const total = variances.reduce((s, v) => s + Math.min(level, v), 0)
  const fill = reverseWaterFilling(variances, total)
  const plain = variances.map((v, i) => 0.5 * Math.log(v / (fill.allocation[i] ?? v)))
  const rates = plain.map((r) => Math.max(options.freeBits, r))
  const errors = variances.map((v, i) => v * Math.exp(-2 * (rates[i] ?? 0)))
  return {
    level,
    rates,
    errors,
    active: plain.filter((r) => r > 1e-12).length,
    distortion: errors.reduce((s, e) => s + e, 0) / (2 * options.noiseVariance),
    rate: rates.reduce((s, r) => s + r, 0),
  }
}
