/**
 * Score distillation sampling (SDS) on the planted three-class mixture of the guidance figures, for the
 * score-distillation figure. The frozen "text-to-image" model is the exact noise predictor of omai's
 * `gaussianMixtureTruth` (each class plays the part of a prompt), guided by the engine's `guidedModel`. Each particle
 * θᵢ ∈ ℝ² is its own parameter vector, and a renderer turns it into a two-pixel "image" xᵢ: the identity, as in the
 * two-dimensional study of Wang et al. (2023), or the bounded x = tanh(θ), whose pixels stay in (−1, 1) as the sigmoid
 * colours of DreamFusion's NeRF stay in (0, 1).
 *
 * Every step draws one noise level t ~ U(tMin, tMax) shared by the particles and fresh noise εᵢ ~ N(0, I) per particle,
 * forms xₜ = α(t) xᵢ + σ(t) εᵢ, evaluates the guided noise prediction ε̂(xₜ, t), and pulls the image-space residual
 * w(t) (ε̂ − εᵢ), with w(t) = σ(t)² (Poole et al., 2023), back through the renderer with the engine's `vjp`. The
 * engine's `sgd` takes the step. With `baseline: false` the εᵢ term is dropped: the estimate keeps its mean and gains
 * variance.
 *
 * `sdsTrace` stands in for a missing engine function (`scoreDistillation` in OMAI_ENGINE_GAPS.md, diffusion-models-2).
 */
import { vjp } from 'omai-engine/autodiff'
import { applyUpdates, sgd } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, uniform } from 'omai-engine/random'
import { guidedModel, sampleDiffusion, type DiffusionModel } from 'omai-engine/stochastic'
import {
  add,
  item,
  mean,
  mul,
  reshape,
  sub,
  tanh,
  tensor,
  toArray,
  toFlat,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'
import { CLASS_MEANS, GUIDANCE_SCHEDULE, MIXTURE } from './guided-sampling'

/** The prompt: one of the three classes, or none (the unconditional model). */
export type Prompt = 0 | 1 | 2 | -1

/** The frozen model for a prompt and a guidance weight w (the engine's scale is 1 + w). */
export function sdsModel(prompt: Prompt, guidance: number): DiffusionModel {
  const unconditional = MIXTURE.model(GUIDANCE_SCHEDULE, 'epsilon')
  if (prompt < 0) return unconditional
  return guidedModel(MIXTURE.conditionalModel(prompt, GUIDANCE_SCHEDULE, 'epsilon'), unconditional, 1 + guidance)
}

/** The renderer from parameters to image. */
export type Renderer = 'identity' | 'bounded'

/** Render parameters `[N, 2]` to images `[N, 2]`. */
export function render(renderer: Renderer, theta: Value): Value {
  return renderer === 'bounded' ? tanh(theta) : theta
}

/** The parameters whose rendering is the image point x (atanh for the bounded renderer, |x| clamped below 0.95). */
export function inverseRender(renderer: Renderer, x: readonly [number, number]): [number, number] {
  if (renderer === 'identity') return [x[0], x[1]]
  const c = (v: number) => Math.atanh(Math.min(0.95, Math.max(-0.95, v)))
  return [c(x[0]), c(x[1])]
}

/** Options of a score-distillation run. */
export interface SdsOptions {
  readonly prompt: Prompt
  /** The classifier-free guidance weight w ≥ 0. */
  readonly guidance: number
  /** Subtract the injected noise ε (the control variate of Poole et al.). */
  readonly baseline: boolean
  readonly renderer: Renderer
  /** Optimisation steps. */
  readonly steps: number
  /** The SGD learning rate. */
  readonly rate: number
  /** The number of particles. */
  readonly particles: number
  /** The image the initial cloud is centred on, and the standard deviation of the cloud in parameter space. */
  readonly start: readonly [number, number]
  readonly spread: number
  /** The range of the noise level t drawn each step (DreamFusion: 0.02 to 0.98). */
  readonly tMin: number
  readonly tMax: number
  readonly seed: number
}

/**
 * A run: the rendered images after every step (flat, row-major `[N, 2]`), the noise level drawn at each step and the
 * root mean square of the parameter gradients.
 */
export interface SdsTrace {
  readonly clouds: number[][]
  readonly gradientRms: number[]
  readonly times: number[]
}

/**
 * Run score distillation with SGD from a Gaussian cloud of particles.
 *
 * @param o - The options.
 * @returns The trace, with `steps + 1` clouds.
 */
export function sdsTrace(o: SdsOptions): SdsTrace {
  const schedule = GUIDANCE_SCHEDULE
  const model = sdsModel(o.prompt, o.guidance)
  const root = keyFromPath(o.seed, 'score-distillation')
  const n = o.particles
  let theta: Tensor = add(mul(normal(foldIn(root, 0), [n, 2]), o.spread), inverseRender(o.renderer, o.start)) as Tensor
  const optimiser = sgd({ learningRate: o.rate })
  let state = optimiser.init(theta)
  const clouds = [Array.from(toFlat(render(o.renderer, theta)))]
  const gradientRms = [Number.NaN]
  const times = [Number.NaN]
  for (let k = 0; k < o.steps; k++) {
    const key = foldIn(root, k + 1)
    const t = o.tMin + (o.tMax - o.tMin) * item(uniform(foldIn(key, 0), [1]))
    const a = schedule.alpha(t)
    const s = schedule.sigma(t)
    const eps = normal(foldIn(key, 1), [n, 2])
    const { out: image, pullback } = vjp((p: Value) => render(o.renderer, p), theta as Value)
    const xt = add(mul(image, a), mul(eps, s))
    const epsHat = model(xt, t)
    const residual = o.baseline ? sub(epsHat, eps) : epsHat
    // The residual is a constant (no gradient through the frozen model); the renderer's Jacobian carries it to θ.
    const gradient = pullback(mul(residual, s * s)) as Tensor
    const g = toFlat(gradient)
    let sq = 0
    for (const v of g) sq += v * v
    gradientRms.push(Math.sqrt(sq / n))
    times.push(t)
    const step = optimiser.update(gradient, state, theta)
    state = step.state
    theta = applyUpdates(theta, step.updates) as Tensor
    clouds.push(Array.from(toFlat(render(o.renderer, theta))))
  }
  return { clouds, gradientRms, times }
}

/**
 * The expected image-space SDS update −E[w(t) (ε̂ − ε)] at each point of a grid, averaged over `levels` noise levels
 * spaced evenly in [tMin, tMax] and `draws` noise draws per level: the edit the frozen model asks of each image.
 *
 * @param prompt - The prompt.
 * @param guidance - The guidance weight.
 * @param points - Image points `[M, 2]`.
 * @param options - The range of t, the number of levels and draws, and the seed.
 * @returns The expected update at each point `[M][2]`.
 */
export function sdsField(
  prompt: Prompt,
  guidance: number,
  points: readonly (readonly [number, number])[],
  options: {
    readonly tMin: number
    readonly tMax: number
    readonly levels: number
    readonly draws: number
    readonly seed: number
  },
): number[][] {
  const model = sdsModel(prompt, guidance)
  const m = points.length
  const k = options.draws
  const x = tensor(points.flatMap((p) => Array.from({ length: k }, () => [p[0], p[1]])))
  let total: Value = tensor(points.map(() => [0, 0]))
  for (let j = 0; j < options.levels; j++) {
    const t = options.tMin + ((options.tMax - options.tMin) * (j + 0.5)) / options.levels
    const a = GUIDANCE_SCHEDULE.alpha(t)
    const s = GUIDANCE_SCHEDULE.sigma(t)
    const eps = normal(keyFromPath(options.seed, 'score-distillation-field', j), [m * k, 2])
    const residual = sub(model(add(mul(x, a), mul(eps, s)), t), eps)
    total = add(total, mean(reshape(mul(residual, -s * s), [m, k, 2]), 1))
  }
  return toArray(mul(total, 1 / options.levels)) as number[][]
}

/**
 * Ancestral (DDPM) samples of the same guided model, with the clean-data estimate clipped to [−1, 1] at every step as
 * image samplers do: the distribution a sampler draws and SDS does not.
 *
 * @param prompt - The prompt.
 * @param guidance - The guidance weight.
 * @param n - The number of samples.
 * @param seed - The seed.
 * @returns The samples as rows.
 */
export function ancestralSamples(prompt: Prompt, guidance: number, n: number, seed: number): number[][] {
  const { x } = sampleDiffusion(
    {
      schedule: GUIDANCE_SCHEDULE,
      model: sdsModel(prompt, guidance),
      shape: [n, 2],
      steps: 100,
      method: 'ddpm',
      clipX0: [-1, 1],
    },
    keyFromPath(seed, 'score-distillation-ancestral'),
  )
  return toArray(x) as number[][]
}

/**
 * Root mean square distance of each point to a class mean (the prompt's, or the nearest for no prompt), and the share
 * of points nearest each class.
 *
 * @param flat - Points, flat `[N, 2]`.
 * @param prompt - The prompt.
 * @returns The distance and the shares.
 */
export function cloudToClasses(flat: readonly number[], prompt: Prompt): { rms: number; shares: number[] } {
  const n = Math.floor(flat.length / 2)
  const shares = CLASS_MEANS.map(() => 0)
  let sq = 0
  for (let i = 0; i < n; i++) {
    const x = flat[2 * i] ?? 0
    const y = flat[2 * i + 1] ?? 0
    let best = 0
    let bestD = Number.POSITIVE_INFINITY
    CLASS_MEANS.forEach((m, k) => {
      const d = (x - m[0]) ** 2 + (y - m[1]) ** 2
      if (d < bestD) {
        bestD = d
        best = k
      }
    })
    const target = prompt < 0 ? undefined : CLASS_MEANS[prompt]
    sq += target ? (x - target[0]) ** 2 + (y - target[1]) ** 2 : bestD
    shares[best] = (shares[best] ?? 0) + 1 / Math.max(n, 1)
  }
  return { rms: Math.sqrt(sq / Math.max(n, 1)), shares }
}
