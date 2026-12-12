/**
 * Classifier-free guidance on a planted two-dimensional mixture, for the guidance figures: three classes, each one
 * isotropic Gaussian component of omai's `gaussianMixtureTruth`, so the conditional and unconditional noise
 * predictions are exact and no network is trained. The guided model is the engine's `guidedModel`; DDIM is the
 * engine's `sampleDiffusion`; static thresholding is the sampler's `clipX0`.
 *
 * `dynamicThresholdModel` stands in for a missing engine function (dynamic thresholding, Saharia et al., 2022): it
 * rescales each sample's clean-data estimate by a high quantile of its absolute values when that quantile exceeds 1.
 */
import { keyFromPath } from 'omai-engine/random'
import { quantile } from 'omai-engine/stats'
import {
  gaussianMixtureTruth,
  guidedModel,
  linearSchedule,
  sampleDiffusion,
  toX0AndNoise,
  type DiffusionModel,
  type NoiseSchedule,
} from 'omai-engine/stochastic'
import { div, mul, sub, tensor, toArray } from 'omai-engine/tensor'

/** The schedule of the guidance figures: the engine's linear variance-preserving schedule (β from 0.1 to 20). */
export const GUIDANCE_SCHEDULE = linearSchedule()

/** Three overlapping classes inside the data range [−1, 1]², equally likely, standard deviation 0.3 each. */
export const CLASS_MEANS: readonly (readonly [number, number])[] = [
  [-0.45, -0.3],
  [0.45, -0.3],
  [0, 0.45],
]
export const CLASS_SD = 0.3
export const CLASS_NAMES = ['left', 'right', 'top'] as const

export const MIXTURE = gaussianMixtureTruth({ means: CLASS_MEANS.map((m) => [...m]), stds: CLASS_SD })

/** How the clean-data estimate is kept in range at each step. */
export type Thresholding = 'none' | 'static' | 'dynamic'

/**
 * Dynamic thresholding as a model wrapper (stand-in for a missing engine function). At each step the noise prediction
 * is turned into a clean-data estimate x̂₀; per sample, s = max(1, quantile of |x̂₀| at level q); x̂₀ is clipped to
 * [−s, s] and divided by s; the noise prediction consistent with the new x̂₀ is returned.
 *
 * @param model - A noise-predicting model.
 * @param schedule - Its schedule.
 * @param level - The quantile level q in [0, 1] (1 takes the largest absolute value).
 * @returns The thresholded model.
 */
export function dynamicThresholdModel(model: DiffusionModel, schedule: NoiseSchedule, level: number): DiffusionModel {
  return (x, t) => {
    const a = schedule.alpha(t)
    const s = schedule.sigma(t)
    const { x0 } = toX0AndNoise('epsilon', model(x, t), x, a, s)
    const rows = toArray(x0) as number[][]
    const fixed = rows.map((row) => {
      const bound = Math.max(1, quantile(row.map(Math.abs), level))
      return row.map((v) => Math.min(bound, Math.max(-bound, v)) / bound)
    })
    return div(sub(x, mul(tensor(fixed), a)), s)
  }
}

/** A guided sampling run: the final samples as rows. */
export interface GuidedRun {
  readonly samples: number[][]
}

/**
 * Sample one class of the mixture with classifier-free guidance weight w (the engine's scale is 1 + w) by DDIM.
 *
 * @param target - The class index.
 * @param weight - The guidance weight w ≥ 0 (0 is the plain conditional model).
 * @param thresholding - How x̂₀ is kept in [−1, 1].
 * @param options - Number of samples, steps and the seed.
 * @returns The samples.
 */
export function guidedRun(
  target: number,
  weight: number,
  thresholding: Thresholding,
  options: { readonly n: number; readonly steps: number; readonly seed: number },
): GuidedRun {
  const schedule = GUIDANCE_SCHEDULE
  const guided = guidedModel(
    MIXTURE.conditionalModel(target, schedule, 'epsilon'),
    MIXTURE.model(schedule, 'epsilon'),
    1 + weight,
  )
  const model = thresholding === 'dynamic' ? dynamicThresholdModel(guided, schedule, 1) : guided
  const { x } = sampleDiffusion(
    {
      schedule,
      model,
      shape: [options.n, 2],
      steps: options.steps,
      method: 'ddim',
      ...(thresholding === 'static' ? { clipX0: [-1, 1] as const } : {}),
    },
    keyFromPath(options.seed, 'guided-mixture'),
  )
  return { samples: toArray(x) as number[][] }
}

/** Data drawn from the mixture, with their classes, for the background of the figure. */
export function mixtureData(n: number, seed: number): { x: number[][]; component: readonly number[] } {
  const draw = MIXTURE.sample(keyFromPath(seed, 'guided-mixture-data'), n)
  return { x: toArray(draw.x) as number[][], component: draw.component }
}

/** Summary of a cloud of samples: mean, spread, share outside [−1, 1]² and share on its boundary. */
export function cloudSummary(samples: readonly (readonly number[])[]) {
  const n = Math.max(samples.length, 1)
  const mx = samples.reduce((acc, p) => acc + (p[0] ?? 0), 0) / n
  const my = samples.reduce((acc, p) => acc + (p[1] ?? 0), 0) / n
  const spread = Math.sqrt(
    samples.reduce((acc, p) => acc + ((p[0] ?? 0) - mx) ** 2 + ((p[1] ?? 0) - my) ** 2, 0) / (2 * n),
  )
  const reach = (p: readonly number[]) => Math.max(Math.abs(p[0] ?? 0), Math.abs(p[1] ?? 0))
  return {
    mean: [mx, my] as const,
    spread,
    outside: samples.filter((p) => reach(p) > 1 + 1e-9).length / n,
    boundary: samples.filter((p) => Math.abs(reach(p) - 1) < 5e-3).length / n,
  }
}
