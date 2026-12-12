/**
 * Inpainting by replacement on a planted two-dimensional mixture, for the conditioning figure. The first coordinate x₁
 * is known (the "pixels outside the hole"); the second, x₂, is generated. At every step of an ancestral (DDPM) sampler
 * the known coordinate is overwritten by a fresh forward-noised copy of its true value, α(t) c + σ(t) ε, and the
 * engine's unconditional exact model fills in the rest (`sampleDiffusion` with `known`). With `rounds` above 1, each
 * step is repeated after noising the result back up one step (resampling, as in RePaint), which lets the generated part
 * react to the known part.
 *
 * The exact conditional p(x₂ | x₁ = c) of the mixture (`conditional` of the engine's `gaussianMixtureTruth`) is the
 * truth the samples are compared with.
 */
import { keyFromPath } from 'omai-engine/random'
import { gaussianMixtureTruth, linearSchedule, sampleDiffusion } from 'omai-engine/stochastic'
import { toArray, toFlat } from 'omai-engine/tensor'

export const INPAINT_SCHEDULE = linearSchedule()

/** Four equally likely blobs: two share the column x₁ ≈ 1.15, so the conditional there is bimodal. */
export const INPAINT_MEANS: readonly (readonly [number, number])[] = [
  [-1.2, 0.9],
  [0, -0.9],
  [1.2, 0.9],
  [1.1, -0.7],
]
export const INPAINT_SD = 0.35
export const INPAINT_MIXTURE = gaussianMixtureTruth({ means: INPAINT_MEANS.map((m) => [...m]), stds: INPAINT_SD })

/**
 * The exact conditional density of x₂ given x₁ = c: a mixture of N(μ_k2, s²) with weights ∝ N(c; μ_k1, s²).
 *
 * @param c - The known value.
 * @param grid - Values of x₂.
 * @returns The density on the grid, the probability that x₂ > 0 and the mean.
 */
export function exactConditional(c: number, grid: readonly number[]) {
  const conditional = INPAINT_MIXTURE.conditional({ mask: [true, false], values: [c, 0] })
  const density = Array.from(
    toFlat(
      conditional.logDensity(
        grid.map((y) => [y]),
        INPAINT_SCHEDULE,
        0,
      ),
    ),
    Math.exp,
  )
  // P(x₂ > 0) and the mean by summing the density over the grid.
  const dy = (grid[1] ?? 0) - (grid[0] ?? 0)
  const upper = density.reduce((acc, p, i) => acc + ((grid[i] ?? 0) > 0 ? p * dy : 0), 0)
  const mean = density.reduce((acc, p, i) => acc + p * (grid[i] ?? 0) * dy, 0)
  return { density, upper, mean }
}

/**
 * Replacement inpainting of x₂ given x₁ = c.
 *
 * @param c - The known first coordinate.
 * @param options - Samples, sampler steps, resampling rounds per step (1: none) and the seed.
 * @returns The generated x₂ values.
 */
export function replacementInpaint(
  c: number,
  options: { readonly n: number; readonly steps: number; readonly rounds: number; readonly seed: number },
): number[] {
  const { x } = sampleDiffusion(
    {
      schedule: INPAINT_SCHEDULE,
      model: INPAINT_MIXTURE.model(INPAINT_SCHEDULE, 'epsilon'),
      shape: [options.n, 2],
      steps: options.steps,
      method: 'ddpm',
      known: { mask: [true, false], values: [c, 0], resample: options.rounds },
    },
    keyFromPath(options.seed, 'replacement-inpainting'),
  )
  return (toArray(x) as number[][]).map((row) => row[1] ?? 0)
}
