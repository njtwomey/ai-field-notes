/**
 * One-dimensional few-step samplers for the consistency and distillation figures, composed from omai-engine: the data
 * are the two-mode mixture `MIXTURE_1D`, whose exact noised score (`gaussianMixtureTruth`) gives an exact teacher, the
 * denoiser D(x; σ) = x + σ² ∇log p_σ(x) of the probability-flow ODE dx/dσ = (x − D(x; σ)) / σ in EDM's parameterisation
 * (`edmSchedule`: x_σ = x₀ + σ ε, σ from 0.002 to 80). Students are small MLPs over [c_in(σ) x, ln(σ) / 4]
 * (`denoiserNetwork`, two hidden SiLU layers of 32) wrapped as D = c_skip x + c_out F with EDM's scalings or, for
 * consistency models, with the boundary-respecting scalings of Song et al. (2023) (`consistencyParameterisation`).
 * Steps with a noise level per sample are the engine's `ddimStep`, `heunStep` and `ddimSample`.
 */
import { keyFromPath } from 'omai-engine/random'
import {
  type DenoiserNetwork,
  denoiserNetwork,
  edmSchedule,
  type LevelDenoiser,
  type Levels,
  networkDenoiser,
  samplerTimes,
} from 'omai-engine/stochastic'
import type { Params } from 'omai-engine/nn'
import { wassersteinDistance } from 'omai-engine/stats/tests'
import { add, mul, reshape, tensor, toFlat, type TensorLike, type Value } from 'omai-engine/tensor'
import { MIXTURE_1D } from './exact-flows'

/** EDM's noise levels: σ from 0.002 to 80, x_σ = x₀ + σ ε. */
export const EDM = edmSchedule()
export const SIGMA_MIN = 0.002
export const SIGMA_MAX = 80
export const SIGMA_DATA = 0.5

/** A column `[B, 1]` from numbers. */
export const column = (values: readonly number[]): Value => reshape(tensor([...values]), [values.length, 1])

/**
 * A fresh student network: inputs [c_in x, ln σ / 4], two hidden SiLU layers of 32, one output; EDM's scalings or the
 * consistency-model scalings (the same raw network, so the same parameters fit either).
 */
export function studentNetwork(parameterisation: 'edm' | 'consistency' = 'edm', seed = 0): DenoiserNetwork {
  return denoiserNetwork({
    dim: 1,
    hidden: [32, 32],
    parameterisation,
    sigmaData: SIGMA_DATA,
    sigmaMin: SIGMA_MIN,
    key: keyFromPath(seed, 21),
  })
}

const EDM_STUDENT = studentNetwork('edm')
const CONSISTENCY_STUDENT = studentNetwork('consistency')

/** The exact denoiser of the mixture, D(x; σ) = x + σ² ∇log p_σ(x), one σ for all rows or one per row. */
export const exactDenoiser: LevelDenoiser = (x, sigma) =>
  add(
    x,
    mul(MIXTURE_1D.score(x, EDM, sigma), typeof sigma === 'number' ? sigma * sigma : column(sigma.map((s) => s * s))),
  )

/** A student denoiser with EDM's preconditioning: D = c_skip x + c_out F. */
export function studentDenoiser(params: Params, x: Value, sigma: Levels): Value {
  return networkDenoiser(EDM_STUDENT, params)(x, sigma)
}

/** A consistency function f(x, σ) = c_skip(σ) x + c_out(σ) F(c_in x, ln σ / 4), with c_skip(ε) = 1 and c_out(ε) = 0. */
export function consistencyFunction(params: Params, x: Value, sigma: Levels): Value {
  return networkDenoiser(CONSISTENCY_STUDENT, params)(x, sigma)
}

/** EDM's ρ = 7 grid of n steps from σ = 80 to 0.002, then 0 (`samplerTimes` with Karras spacing). */
export function karrasGrid(n: number): number[] {
  return samplerTimes(EDM, n, { spacing: 'karras' })
}

/** 20,000 draws from the mixture, the reference sample for distances (sampling noise of the distance about 0.03 at 2,000 draws). */
export const REFERENCE: number[] = Array.from(toFlat(MIXTURE_1D.sample(keyFromPath(0, 26), 20000).x))

/** The 1-Wasserstein distance between samples and a reference sample (`wassersteinDistance`). */
export function w1(samples: TensorLike | readonly number[], reference: readonly number[]): number {
  const flat = Array.isArray(samples) ? (samples as number[]).flat() : Array.from(toFlat(samples as Value))
  return wassersteinDistance(flat, [...reference])
}
