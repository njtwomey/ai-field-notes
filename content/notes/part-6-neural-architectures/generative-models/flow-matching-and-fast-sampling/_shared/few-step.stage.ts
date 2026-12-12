/**
 * The training runs of the consistency-model and distillation figures, in the site's stage worker, on the 1-D mixture
 * of `few-step.ts` with the exact probability-flow ODE as the teacher. Training data are 20,000 draws of the mixture.
 *
 * - Consistency distillation (Song et al., 2023; `consistencyTrainer` with a teacher): draw a data point x₀, a level
 *   index n and x = x₀ + σ_{n+1} z; one Heun step of the teacher gives x̂ at σ_n; the loss is
 *   (f_θ(x, σ_{n+1}) − f_θ⁻(x̂, σ_n))², with θ⁻ an exponential moving average of θ, over N = 18 levels spaced by EDM's
 *   ρ = 7 rule.
 * - Progressive distillation (Salimans and Ho, 2022; `progressiveDistillation`): from a 16-step DDIM teacher, each
 *   round trains a student whose one DDIM step matches two teacher steps, halving the steps: 8, 4, 2, 1. The first
 *   student starts from scratch, each later one from the student before it.
 * - Direct distillation (Luhman and Luhman, 2021): a one-step map from x_T to the 16-step teacher's sample, by
 *   regression with `valueAndGrad` and `applyUpdates`.
 *
 * Every run uses Adam with cosine decay.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import type { Params } from 'omai-engine/nn'
import { adam, applyUpdates, cosineDecay } from 'omai-engine/optim'
import { keyFromPath, normal, randint } from 'omai-engine/random'
import { consistencyTrainer, ddimSample, progressiveDistillation } from 'omai-engine/stochastic'
import { mean, mul, square, sub, take, tensor, toArray, type Value } from 'omai-engine/tensor'
import { type Algorithm, runAlgorithm } from 'omai-engine/trace'
import { MIXTURE_1D } from './exact-flows'
import { exactDenoiser, karrasGrid, SIGMA_MAX, studentDenoiser, studentNetwork } from './few-step'
import { packParams, type PackedParams } from './velocity-net'

const BATCH = 128
/** The training data: draws of the mixture `[20000, 1]`. */
const TRAIN = MIXTURE_1D.sample(keyFromPath(0, 27), 20000).x

/** A loss curve: the mean minibatch loss over 40 windows. */
export interface LossCurve {
  readonly step: number[]
  readonly value: number[]
}

/** The mean of per-step losses over windows of steps/40 steps. */
function windowed(losses: readonly number[]): LossCurve {
  const every = Math.max(1, Math.floor(losses.length / 40))
  const curve = { step: [] as number[], value: [] as number[] }
  let total = 0
  losses.forEach((value, s) => {
    total += value
    if ((s + 1) % every === 0 || s + 1 === losses.length) {
      curve.step.push(s + 1)
      curve.value.push(total / ((s % every) + 1))
      total = 0
    }
  })
  return curve
}

/** Run an algorithm whose state carries the step's `loss`, collecting the losses and reporting progress. */
function run<S extends { readonly loss: number }, P extends string>(
  algorithm: Algorithm<S, P>,
  steps: number,
  seed: number,
  progress: (fraction: number) => void,
  onStep: (before: S, after: S) => void = () => {},
): { state: S; losses: number[] } {
  const losses: number[] = []
  const every = Math.max(1, Math.floor(steps / 40))
  const tracked: Algorithm<S, P> = {
    ...algorithm,
    step: (state, ctx) => {
      const next = algorithm.step(state, ctx)
      losses.push(next.loss)
      onStep(state, next)
      if (losses.length % every === 0 || losses.length === steps) progress(losses.length / steps)
      return next
    },
  }
  const { state } = runAlgorithm(tracked, { maxSteps: steps, key: keyFromPath(0, seed) })
  return { state, losses }
}

/** The 18 noise levels of consistency training, ascending from 0.002 to 80. */
export const CONSISTENCY_LEVELS = karrasGrid(18).slice(0, 18).reverse()

/** Options of {@link trainConsistency}. */
export interface ConsistencyInput {
  readonly steps: number
  readonly rate: number
  /** The EMA rate μ of the target network. */
  readonly ema: number
}

/** The trained consistency model and its loss curve. */
export interface ConsistencyResult {
  readonly params: PackedParams
  readonly loss: LossCurve
}

/**
 * Consistency distillation with the exact teacher.
 *
 * @param input - Training steps, learning rate and EMA rate.
 * @param progress - Reports the fraction done.
 * @returns The packed parameters and the loss curve.
 */
export function trainConsistency(input: ConsistencyInput, progress: (fraction: number) => void): ConsistencyResult {
  const algorithm = consistencyTrainer({
    network: studentNetwork('consistency'),
    data: TRAIN,
    optimizer: adam({ learningRate: cosineDecay(input.rate, input.steps, 0.05) }),
    steps: input.steps,
    batchSize: BATCH,
    levels: CONSISTENCY_LEVELS,
    teacher: exactDenoiser,
    solver: 'heun',
    ema: input.ema,
  })
  const { state, losses } = run(algorithm, input.steps, 22, progress)
  return { params: packParams(state.params as Params), loss: windowed(losses) }
}

/** Options of {@link distilProgressive}. */
export interface DistillationInput {
  readonly stepsPerRound: number
  readonly rate: number
}

/** The students: each round's grid and parameters, and the direct one-step student. */
export interface DistillationResult {
  readonly rounds: { readonly grid: number[]; readonly params: PackedParams }[]
  readonly direct: PackedParams
}

/** The teacher's grid: 16 DDIM steps with EDM's ρ = 7 spacing. */
export const TEACHER_GRID = karrasGrid(16)

/** Run `steps` Adam steps on a loss of the parameters, from `start`. */
function optimise(
  start: Params,
  steps: number,
  rate: number,
  loss: (params: Params, step: number) => Value,
  onProgress: (fraction: number) => void,
): Params {
  const optimizer = adam({ learningRate: cosineDecay(rate, steps, 0.05) })
  let params = start
  let state = optimizer.init(params)
  const every = Math.max(1, Math.floor(steps / 40))
  for (let s = 0; s < steps; s++) {
    const { grad } = valueAndGrad((p: unknown) => loss(p as Params, s))(params)
    const { updates, state: next } = optimizer.update(grad, state, params)
    params = applyUpdates(params, updates) as Params
    state = next
    if ((s + 1) % every === 0 || s + 1 === steps) onProgress((s + 1) / steps)
  }
  return params
}

/**
 * Progressive distillation 16 → 8 → 4 → 2 → 1 and a direct one-step student.
 *
 * @param input - Training steps per round and learning rate.
 * @param progress - Reports the fraction done.
 * @returns The students.
 */
export function distilProgressive(input: DistillationInput, progress: (fraction: number) => void): DistillationResult {
  const steps = input.stepsPerRound
  const rounds: { grid: number[]; params: PackedParams }[] = []
  const algorithm = progressiveDistillation({
    teacher: exactDenoiser,
    network: studentNetwork('edm'),
    data: TRAIN,
    grid: TEACHER_GRID,
    rounds: 4,
    steps,
    optimizer: adam({ learningRate: cosineDecay(input.rate, steps, 0.05) }),
    batchSize: BATCH,
  })
  // Each round's student steps through every 2^(round + 1)-th level of the teacher's grid.
  run(
    algorithm,
    4 * steps,
    23,
    (f) => progress(0.8 * f),
    (before, after) => {
      if (after.round > before.round)
        rounds.push({
          grid: TEACHER_GRID.filter((_, i) => i % 2 ** after.round === 0),
          params: packParams(after.params as Params),
        })
    },
  )

  // Direct distillation: regress the 16-step teacher's sample on its starting noise.
  const starts = mul(normal(keyFromPath(0, 24), [1024, 1]), SIGMA_MAX)
  const ends = tensor(toArray(ddimSample(exactDenoiser, TEACHER_GRID, starts)) as number[][])
  const direct = optimise(
    studentNetwork('edm').module.params as Params,
    steps,
    input.rate,
    (p, s) => {
      const rows = randint(keyFromPath(0, 25, s), [BATCH], 0, 1024)
      return mean(square(sub(studentDenoiser(p, take(starts, rows, 0), SIGMA_MAX), take(ends, rows, 0))))
    },
    (f) => progress(0.8 + 0.2 * f),
  )
  return { rounds, direct: packParams(direct) }
}
