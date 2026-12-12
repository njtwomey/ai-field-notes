/**
 * The training runs of the consistency-model and distillation figures, in the site's stage worker, on the 1-D mixture
 * of `few-step.ts` with the exact probability-flow ODE as the teacher.
 *
 * - Consistency distillation (Song et al., 2023): draw a data point x₀, a level index n and x = x₀ + σ_{n+1} z; one Heun
 *   step of the teacher gives x̂ at σ_n; the loss is (f_θ(x, σ_{n+1}) − f_θ⁻(x̂, σ_n))², with θ⁻ an exponential moving
 *   average of θ, over N = 18 levels spaced by EDM's ρ = 7 rule.
 * - Progressive distillation (Salimans and Ho, 2022): from a 16-step DDIM teacher, each round trains a student whose
 *   one DDIM step matches two teacher steps, halving the steps: 8, 4, 2, 1. The first student starts from scratch, each
 *   later one from the student before it.
 * - Direct distillation (Luhman and Luhman, 2021): a one-step map from x_T to the 16-step teacher's sample, by regression.
 *
 * Training uses `valueAndGrad`, Adam with cosine decay and `applyUpdates` from the engine.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import type { Params } from 'omai-engine/nn'
import { adam, applyUpdates, cosineDecay } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, randint } from 'omai-engine/random'
import {
  add,
  item,
  mean,
  mul,
  square,
  sub,
  take,
  tensor,
  toArray,
  toFlat,
  treeMap,
  type Value,
} from 'omai-engine/tensor'
import { MIXTURE_1D } from './exact-flows'
import {
  column,
  consistencyFunction,
  ddimSample,
  ddimStep,
  exactDenoiser,
  heunStep,
  karrasGrid,
  SIGMA_MAX,
  studentDenoiser,
  studentNetwork,
} from './few-step'
import { packParams, type PackedParams } from './velocity-net'

const BATCH = 128

/** A loss curve: the mean minibatch loss over 40 windows. */
export interface LossCurve {
  readonly step: number[]
  readonly value: number[]
}

/** Run `steps` Adam steps on a loss of the parameters, from `start`. */
function optimise(
  start: Params,
  steps: number,
  rate: number,
  loss: (params: Params, step: number) => Value,
  after: (params: Params, step: number) => void,
  onProgress: (fraction: number) => void,
): { params: Params; loss: LossCurve } {
  const optimizer = adam({ learningRate: cosineDecay(rate, steps, 0.05) })
  let params = start
  let state = optimizer.init(params)
  const curve = { step: [] as number[], value: [] as number[] }
  const every = Math.max(1, Math.floor(steps / 40))
  let total = 0
  for (let s = 0; s < steps; s++) {
    const { value, grad } = valueAndGrad((p: unknown) => loss(p as Params, s))(params)
    const { updates, state: next } = optimizer.update(grad, state, params)
    params = applyUpdates(params, updates) as Params
    state = next
    after(params, s)
    total += item(value)
    if ((s + 1) % every === 0 || s + 1 === steps) {
      curve.step.push(s + 1)
      curve.value.push(total / ((s % every) + 1))
      total = 0
      onProgress((s + 1) / steps)
    }
  }
  return { params, loss: curve }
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
  const levels = CONSISTENCY_LEVELS
  let target: Params = studentNetwork().params
  const batch = (s: number) => {
    const key = keyFromPath(0, 22, s)
    const x0 = MIXTURE_1D.sample(foldIn(key, 0), BATCH).x
    const n = Array.from(toFlat(randint(foldIn(key, 1), [BATCH], 0, levels.length - 1)))
    const lower = n.map((i) => levels[i] ?? 0)
    const upper = n.map((i) => levels[i + 1] ?? 0)
    const x = add(x0, mul(normal(foldIn(key, 2), [BATCH, 1]), column(upper)))
    const xHat = heunStep(exactDenoiser, x, upper, lower)
    // The target network's output is a constant of the loss: rebuilt from plain numbers, it carries no gradient.
    const goal = tensor(toArray(consistencyFunction(target, xHat, lower)) as number[][])
    return { x, upper, goal }
  }
  const run = optimise(
    studentNetwork().params,
    input.steps,
    input.rate,
    (p, s) => {
      const { x, upper, goal } = batch(s)
      return mean(square(sub(consistencyFunction(p, x, upper), goal)))
    },
    (p) => {
      target = treeMap((a, b) => add(mul(a, input.ema), mul(b, 1 - input.ema)), target, p)
    },
    progress,
  )
  return { params: packParams(run.params), loss: run.loss }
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

/**
 * Progressive distillation 16 → 8 → 4 → 2 → 1 and a direct one-step student.
 *
 * @param input - Training steps per round and learning rate.
 * @param progress - Reports the fraction done.
 * @returns The students.
 */
export function distilProgressive(input: DistillationInput, progress: (fraction: number) => void): DistillationResult {
  const work = 5 * input.stepsPerRound
  let done = 0
  const report = (fraction: number) => progress((done + fraction * input.stepsPerRound) / work)
  const rounds: { grid: number[]; params: PackedParams }[] = []
  let teacher = exactDenoiser
  let teacherGrid = TEACHER_GRID
  let params = studentNetwork().params
  for (let r = 0; r < 4; r++) {
    const grid = teacherGrid.filter((_, i) => i % 2 === 0)
    const steps = grid.length - 1
    const frozenTeacher = teacher
    const fine = teacherGrid
    const run = optimise(
      params,
      input.stepsPerRound,
      input.rate,
      (p, s) => {
        const key = keyFromPath(0, 23, r, s)
        const x0 = MIXTURE_1D.sample(foldIn(key, 0), BATCH).x
        const j = Array.from(toFlat(randint(foldIn(key, 1), [BATCH], 0, steps)))
        const from = j.map((i) => grid[i] ?? 0)
        const mid = j.map((i) => fine[2 * i + 1] ?? 0)
        const to = j.map((i) => grid[i + 1] ?? 0)
        const x = add(x0, mul(normal(foldIn(key, 2), [BATCH, 1]), column(from)))
        const xMid = ddimStep(x, frozenTeacher(x, from), from, mid)
        const xEnd = ddimStep(xMid, frozenTeacher(xMid, mid), mid, to)
        // The clean estimate whose single DDIM step from `from` lands on the teacher's two-step result.
        const ratio = to.map((v, i) => v / (from[i] ?? 1))
        const goal = mul(sub(xEnd, mul(x, column(ratio))), column(ratio.map((q) => 1 / (1 - q))))
        const fixed = tensor(toArray(goal) as number[][])
        return mean(square(sub(studentDenoiser(p, x, from), fixed)))
      },
      () => {},
      report,
    )
    done += input.stepsPerRound
    params = run.params
    const student = run.params
    teacher = (x, sigma) => studentDenoiser(student, x, sigma)
    teacherGrid = grid
    rounds.push({ grid, params: packParams(student) })
  }
  // Direct distillation: regress the 16-step teacher's sample on its starting noise.
  const starts = mul(normal(keyFromPath(0, 24), [1024, 1]), SIGMA_MAX)
  const ends = tensor(toArray(ddimSample(exactDenoiser, TEACHER_GRID, starts)) as number[][])
  const top = new Array<number>(BATCH).fill(SIGMA_MAX)
  const direct = optimise(
    studentNetwork().params,
    input.stepsPerRound,
    input.rate,
    (p, s) => {
      const rows = randint(keyFromPath(0, 25, s), [BATCH], 0, 1024)
      return mean(square(sub(studentDenoiser(p, take(starts, rows, 0), top), take(ends, rows, 0))))
    },
    () => {},
    report,
  )
  return { rounds, direct: packParams(direct.params) }
}
