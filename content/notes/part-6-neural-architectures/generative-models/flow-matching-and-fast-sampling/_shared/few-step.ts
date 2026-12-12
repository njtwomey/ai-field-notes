/**
 * One-dimensional few-step samplers for the consistency and distillation figures, composed from omai-engine: the data
 * are the two-mode mixture `MIXTURE_1D`, whose exact noised score (`gaussianMixtureTruth`) gives an exact teacher, the
 * denoiser D(x; σ) = x + σ² ∇log p_σ(x) of the probability-flow ODE dx/dσ = (x − D(x; σ)) / σ in EDM's parameterisation
 * (`edmSchedule`: x_σ = x₀ + σ ε, σ from 0.002 to 80). Students are small MLPs (`mlp`, SiLU) over
 * [c_in(σ) x, ln(σ) / 4] wrapped as D = c_skip x + c_out F (`edmPreconditioning`) or, for consistency models, with the
 * boundary-respecting coefficients of Song et al. (2023).
 *
 * `ddimStep` and `heunStep` take one step with a different noise level per sample. They stand in for a missing engine
 * function: omai's `diffusionSampler` steps a whole batch at one time.
 */
import { mlp, type Params, SiLU } from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import { edmPreconditioning, edmSchedule, samplerTimes } from 'omai-engine/stochastic'
import { wassersteinDistance } from 'omai-engine/stats/tests'
import { add, concat, mul, reshape, sub, tensor, toFlat, type TensorLike, type Value } from 'omai-engine/tensor'
import { MIXTURE_1D } from './exact-flows'

/** EDM's noise levels: σ from 0.002 to 80, x_σ = x₀ + σ ε. */
export const EDM = edmSchedule()
export const SIGMA_MIN = 0.002
export const SIGMA_MAX = 80
export const SIGMA_DATA = 0.5

/** A column `[B, 1]` from numbers. */
export const column = (values: readonly number[]): Value => reshape(tensor([...values]), [values.length, 1])

/** A fresh student network: inputs [c_in x, ln σ / 4], two hidden SiLU layers of 32, one output. */
export function studentNetwork(seed = 0) {
  return mlp([2, 32, 32, 1], { activation: () => new SiLU(), key: keyFromPath(seed, 21) })
}

/** The exact denoiser of the mixture, D(x; σ) = x + σ² ∇log p_σ(x), one σ per row. */
export function exactDenoiser(x: Value, sigma: readonly number[]): Value {
  return add(x, mul(MIXTURE_1D.score(x, EDM, sigma), column(sigma.map((s) => s * s))))
}

/** The network's raw output F at [c_in x, ln σ / 4]. */
function rawOutput(params: Params, x: Value, sigma: readonly number[]): Value {
  const net = studentNetwork()
  const input = concat(
    [
      mul(x, column(sigma.map((s) => edmPreconditioning(s, SIGMA_DATA).cIn))),
      column(sigma.map((s) => Math.log(s) / 4)),
    ],
    1,
  )
  return net.apply(params, input)
}

/** A student denoiser with EDM's preconditioning: D = c_skip x + c_out F. */
export function studentDenoiser(params: Params, x: Value, sigma: readonly number[]): Value {
  const c = sigma.map((s) => edmPreconditioning(s, SIGMA_DATA))
  return add(mul(x, column(c.map((v) => v.cSkip))), mul(rawOutput(params, x, sigma), column(c.map((v) => v.cOut))))
}

/**
 * The skip and output coefficients of a consistency model (Song et al., 2023): c_skip = σ_d² / ((σ − ε)² + σ_d²) and
 * c_out = σ_d (σ − ε) / √(σ_d² + σ²), so that c_skip(ε) = 1 and c_out(ε) = 0.
 */
export function consistencyCoefficients(sigma: number): { readonly cSkip: number; readonly cOut: number } {
  const d2 = SIGMA_DATA * SIGMA_DATA
  return {
    cSkip: d2 / ((sigma - SIGMA_MIN) ** 2 + d2),
    cOut: (SIGMA_DATA * (sigma - SIGMA_MIN)) / Math.sqrt(d2 + sigma * sigma),
  }
}

/** A consistency function f(x, σ) = c_skip(σ) x + c_out(σ) F(c_in x, ln σ / 4), one σ per row. */
export function consistencyFunction(params: Params, x: Value, sigma: readonly number[]): Value {
  const c = sigma.map(consistencyCoefficients)
  return add(mul(x, column(c.map((v) => v.cSkip))), mul(rawOutput(params, x, sigma), column(c.map((v) => v.cOut))))
}

/** A denoiser: the clean-data estimate at x for one noise level per row. */
export type Denoiser = (x: Value, sigma: readonly number[]) => Value

/** One deterministic DDIM step (an Euler step of the probability-flow ODE in σ): x' = D + (σ' / σ)(x − D). */
export function ddimStep(x: Value, denoised: Value, from: readonly number[], to: readonly number[]): Value {
  return add(denoised, mul(sub(x, denoised), column(to.map((s, i) => s / (from[i] ?? 1)))))
}

/** One Heun step of dx/dσ = (x − D(x; σ)) / σ from `from` to `to` (Euler when `to` is 0). */
export function heunStep(denoise: Denoiser, x: Value, from: readonly number[], to: readonly number[]): Value {
  const slope = (y: Value, s: readonly number[]) => mul(sub(y, denoise(y, s)), column(s.map((v) => 1 / v)))
  const h = column(to.map((s, i) => s - (from[i] ?? 0)))
  const d1 = slope(x, from)
  const euler = add(x, mul(d1, h))
  if (to.some((s) => s === 0)) return euler
  return add(x, mul(add(d1, slope(euler, to)), mul(h, 0.5)))
}

/** Deterministic DDIM through a decreasing grid of noise levels ending at 0, from `x` at grid[0]. */
export function ddimSample(denoise: Denoiser, grid: readonly number[], x: Value): Value {
  let y = x
  const n = x.shape[0] ?? 1
  for (let i = 0; i + 1 < grid.length; i++) {
    const from = new Array<number>(n).fill(grid[i] ?? 0)
    const to = new Array<number>(n).fill(grid[i + 1] ?? 0)
    y = ddimStep(y, denoise(y, from), from, to)
  }
  return y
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
