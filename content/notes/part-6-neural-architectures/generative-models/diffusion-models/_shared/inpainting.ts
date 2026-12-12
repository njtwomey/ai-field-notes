/**
 * Inpainting by replacement on a planted two-dimensional mixture, for the conditioning figure. The first coordinate x₁
 * is known (the "pixels outside the hole"); the second, x₂, is generated. At every step of an ancestral (DDPM) sampler
 * the known coordinate is overwritten by a fresh forward-noised copy of its true value, α(t) c + σ(t) ε, and the
 * engine's unconditional exact model fills in the rest. With `rounds` above 1, each step is repeated after noising the
 * result back up one step (resampling, as in RePaint), which lets the generated part react to the known part.
 *
 * The exact conditional p(x₂ | x₁ = c) of the mixture is the truth the samples are compared with.
 */
import { foldIn, keyFromPath, normal } from 'omai-engine/random'
import {
  diffusionSampler,
  gaussianMixtureTruth,
  linearSchedule,
  samplerTimes,
  type SamplerState,
} from 'omai-engine/stochastic'
import { add, mul, tensor, toArray, toFlat, type Tensor } from 'omai-engine/tensor'
import { nullTracer, startRun, stepContext } from 'omai-engine/trace'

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
 * @returns The density on the grid, the component weights and the probability that x₂ > 0.
 */
export function exactConditional(c: number, grid: readonly number[]) {
  const s = INPAINT_SD
  const logw = INPAINT_MEANS.map((m) => -0.5 * ((c - m[0]) / s) ** 2)
  const top = Math.max(...logw)
  const raw = logw.map((v) => Math.exp(v - top))
  const total = raw.reduce((a, b) => a + b, 0)
  const weights = raw.map((v) => v / total)
  const norm = 1 / (s * Math.sqrt(2 * Math.PI))
  const density = grid.map((y) =>
    weights.reduce((acc, w, k) => acc + w * norm * Math.exp(-0.5 * ((y - (INPAINT_MEANS[k]?.[1] ?? 0)) / s) ** 2), 0),
  )
  // P(x₂ > 0) and the mean by summing the density over the grid.
  const dy = (grid[1] ?? 0) - (grid[0] ?? 0)
  const upper = density.reduce((acc, p, i) => acc + ((grid[i] ?? 0) > 0 ? p * dy : 0), 0)
  const mean = density.reduce((acc, p, i) => acc + p * (grid[i] ?? 0) * dy, 0)
  return { density, weights, upper, mean }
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
  const schedule = INPAINT_SCHEDULE
  const { n, steps, rounds } = options
  const algorithm = diffusionSampler({
    schedule,
    model: INPAINT_MIXTURE.model(schedule, 'epsilon'),
    shape: [n, 2],
    steps,
    method: 'ddpm',
  })
  const run = startRun(nullTracer, { name: 'replacement-inpainting', seed: options.seed, config: {} })
  const root = keyFromPath(options.seed, 'replacement-inpainting')
  const times = samplerTimes(schedule, steps)
  let draws = 0
  const fresh = (): Float64Array => Float64Array.from(toFlat(normal(foldIn(root, 100000 + draws++), [n, 2])))
  /** Overwrite the known coordinate with α(t) c + σ(t) ε. */
  const replace = (x: Tensor, t: number): Tensor => {
    const a = schedule.alpha(t)
    const s = schedule.sigma(t)
    const e = fresh()
    const flat = Float64Array.from(toFlat(x))
    for (let r = 0; r < n; r++) flat[2 * r] = a * c + s * (e[2 * r] ?? 0)
    return tensor(Array.from({ length: n }, (_, r) => [flat[2 * r] ?? 0, flat[2 * r + 1] ?? 0]))
  }
  /** Noise a state at time s back up to time t > s: x_t = (α_t / α_s) x_s + √(σ_t² − (α_t / α_s)² σ_s²) ε. */
  const renoise = (x: Tensor, s: number, t: number): Tensor => {
    const ratio = schedule.alpha(t) / schedule.alpha(s)
    const sd = Math.sqrt(Math.max(schedule.sigma(t) ** 2 - ratio ** 2 * schedule.sigma(s) ** 2, 0))
    return add(mul(x, ratio), mul(normal(foldIn(root, 100000 + draws++), [n, 2]), sd)) as Tensor
  }
  let state: SamplerState = algorithm.init(foldIn(root, 0))
  state = { ...state, x: replace(state.x, times[0] ?? schedule.tMax) }
  for (let i = 0; i < steps; i++) {
    const t = times[i] ?? 0
    const s = times[i + 1] ?? 0
    for (let u = 0; u < rounds; u++) {
      const before = state
      const next = algorithm.step(before, stepContext(i, foldIn(root, 1 + i * 64 + u), run))
      const fixed = { ...next, x: replace(next.x, s) }
      state = u < rounds - 1 && s > 0 ? { ...before, x: renoise(fixed.x, s, t) } : fixed
    }
  }
  return (toArray(state.x) as number[][]).map((row) => row[1] ?? 0)
}
