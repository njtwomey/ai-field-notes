/**
 * Noise-level arithmetic for the design-space and latent-diffusion figures, composed from omai-engine's schedules: the
 * log signal-to-noise ratio of the linear, cosine and sigmoid variance-preserving schedules and of EDM's ρ-spaced
 * sampler, the training emphasis each recipe puts on each noise level, and the shift of the log-SNR when the data do
 * not have unit variance.
 *
 * Every recipe below is measured in one currency (Kingma and Gao, 2023): the weight on the noise-prediction error
 * ‖ε̂ − ε‖² per unit of log-SNR λ = log(α² / σ²), that is, the weight a recipe puts on that error times the density of
 * its training noise levels. The evidence lower bound weights every λ equally in this currency.
 */
import {
  cosineSchedule,
  edmSchedule,
  linearSchedule,
  lossWeightDensity,
  samplerTimes,
  sigmoidSchedule,
  timeAtLogSnr,
  type DiffusionWeighting,
  type NoiseSchedule,
} from 'omai-engine/stochastic'
import { toFlat } from 'omai-engine/tensor'

export type ScheduleName = 'linear' | 'cosine' | 'sigmoid'

/** The three variance-preserving schedules, with the engine's defaults (linear: β from 0.1 to 20). */
export const VP_SCHEDULES: Readonly<Record<ScheduleName, NoiseSchedule>> = {
  linear: linearSchedule(),
  cosine: cosineSchedule(),
  sigmoid: sigmoidSchedule(),
}

/** EDM's noise levels: σ from 0.002 to 80 with ρ = 7 spacing (Karras et al., 2022). */
export const EDM = edmSchedule()

/**
 * The log-SNR λ(t) of a schedule on a grid of times, NaN outside the times the schedule covers.
 *
 * @param schedule - The schedule.
 * @param times - Times in [0, 1].
 * @returns λ at each time.
 */
export function logSnrCurve(schedule: NoiseSchedule, times: readonly number[]): number[] {
  return times.map((t) => (t >= schedule.tMin && t <= schedule.tMax ? schedule.logSnr(t) : Number.NaN))
}

/**
 * EDM's sampler noise levels as a curve: the ρ = 7 spacing of n levels from σ_max to σ_min, each placed at
 * t = 1 − i / (n − 1), so step 0 (pure noise) sits at t = 1 like the other schedules. λ = −2 log σ.
 *
 * @param n - The number of levels.
 * @returns The times and log-SNRs of the levels.
 */
export function edmLevels(n: number): { t: number[]; logSnr: number[] } {
  const sigmas = samplerTimes(EDM, n, { spacing: 'karras' }).slice(0, n)
  return {
    t: sigmas.map((_, i) => (n === 1 ? 1 : 1 - i / (n - 1))),
    logSnr: sigmas.map((s) => -2 * Math.log(s)),
  }
}

/**
 * The sampler times of a variance-preserving schedule (uniform in t) and their log-SNRs, without the final zero.
 *
 * @param schedule - The schedule.
 * @param n - The number of steps.
 * @returns Times and log-SNRs.
 */
export function vpLevels(schedule: NoiseSchedule, n: number): { t: number[]; logSnr: number[] } {
  const t = samplerTimes(schedule, n).slice(0, n)
  return { t, logSnr: t.map((u) => schedule.logSnr(u)) }
}

/** A training recipe: how noise levels are drawn and how errors are weighted. */
export interface Recipe {
  readonly name: string
  /** Uniform t on a variance-preserving schedule with a weighting, or EDM's log-normal σ with its weighting. */
  readonly kind: 'uniform-t' | 'edm'
  readonly schedule?: ScheduleName
  readonly weighting: DiffusionWeighting
}

export const RECIPES: readonly Recipe[] = [
  { name: 'ε loss, linear schedule (DDPM)', kind: 'uniform-t', schedule: 'linear', weighting: 'simple' },
  { name: 'v loss, cosine schedule', kind: 'uniform-t', schedule: 'cosine', weighting: 'snr-plus-one' },
  { name: 'min-SNR-5, cosine schedule', kind: 'uniform-t', schedule: 'cosine', weighting: 'min-snr' },
  { name: 'EDM: log-normal σ, λ(σ) weight', kind: 'edm', weighting: 'edm' },
]

/**
 * The training emphasis of a recipe per unit of log-SNR, normalised to a peak of 1 over the grid: the engine's
 * `lossWeightDensity`. The weight on the ε error is the clean-sample weight times e^(−λ); uniform t contributes the
 * density 1 / |dλ/dt|, and EDM's ln σ ~ N(−1.2, 1.2²) contributes N(−λ/2) / 2.
 *
 * @param recipe - The recipe.
 * @param lambdas - The log-SNR grid.
 * @returns The normalised emphasis (NaN where the recipe never trains).
 */
export function trainingEmphasis(recipe: Recipe, lambdas: readonly number[]): number[] {
  const schedule = recipe.kind === 'edm' ? EDM : VP_SCHEDULES[recipe.schedule ?? 'linear']
  const density = lossWeightDensity(schedule, recipe.weighting, [...lambdas], {
    sampling: recipe.kind === 'edm' ? { logNormal: [-1.2, 1.2] } : 'uniform-t',
    normalise: true,
  })
  return Array.from(toFlat(density), (v) => (v > 0 ? v : Number.NaN))
}

/**
 * The log-SNR the noise actually meets when the data have standard deviation s instead of 1: x_t = α z + σ ε with
 * Var z = s² has SNR α² s² / σ², a shift of 2 log s.
 *
 * @param schedule - The schedule.
 * @param times - The times.
 * @param scale - The data's standard deviation s.
 * @returns The effective log-SNR at each time.
 */
export function effectiveLogSnr(schedule: NoiseSchedule, times: readonly number[], scale: number): number[] {
  const shift = 2 * Math.log(scale)
  return logSnrCurve(schedule, times).map((v) => v + shift)
}

/**
 * The time at which signal and noise have equal variance (effective log-SNR 0), or NaN when the schedule never gets
 * there.
 *
 * @param schedule - The schedule.
 * @param scale - The data's standard deviation.
 * @returns The time.
 */
export function crossoverTime(schedule: NoiseSchedule, scale: number): number {
  const target = -2 * Math.log(scale)
  if (target > schedule.logSnr(schedule.tMin) || target < schedule.logSnr(schedule.tMax)) return Number.NaN
  return timeAtLogSnr(schedule, target)
}
