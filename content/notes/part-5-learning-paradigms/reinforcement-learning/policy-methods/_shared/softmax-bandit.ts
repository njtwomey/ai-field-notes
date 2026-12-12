/**
 * A three-armed bandit with a softmax policy over two free logits, π_θ = softmax(θ₁, θ₂, 0): the expected reward, its
 * gradient, the Fisher matrix (the Hessian of the KL divergence from a fixed policy), vanilla and natural gradient
 * ascent, and one TRPO update (conjugate-gradient direction, scaling to the KL ellipse, backtracking line search). Every
 * derivative is omai's autodiff, the natural direction omai's `naturalGradientDirection`, the TRPO step omai's
 * `trpoStep` and its line search omai's `trpoLineSearch`; this module only composes them for the figures of the
 * policy-methods notes.
 */
import { trpoLineSearch, trpoStep } from 'omai-engine/agents'
import { grad, hessian } from 'omai-engine/autodiff'
import { relativeEntropy } from 'omai-engine/information'
import { naturalGradientDirection } from 'omai-engine/optim'
import { item, matmul, mul, softmax, sum, tensor, toArray, type Value } from 'omai-engine/tensor'

export type Vec2 = [number, number]

/** Logits (θ₁, θ₂, 0) from the two parameters. */
const EMBED = tensor([
  [1, 0],
  [0, 1],
  [0, 0],
])
const probsOf = (theta: Value) => softmax(matmul(EMBED, theta))

/** The policy's three action probabilities. */
export const policyOf = (theta: Vec2): number[] => toArray(probsOf(tensor(theta))) as number[]

/** The expected reward J(θ) = Σ_a π_θ(a) r_a. */
export const expectedReward = (theta: Vec2, rewards: readonly number[]) =>
  item(sum(mul(probsOf(tensor(theta)), tensor([...rewards]))))

/** ∇J(θ), by reverse-mode autodiff. */
export function rewardGradient(theta: Vec2, rewards: readonly number[]): Vec2 {
  const r = tensor([...rewards])
  const g = toArray(grad((t: Value) => sum(mul(probsOf(t), r)))(tensor(theta))) as number[]
  return [g[0], g[1]]
}

/** KL(π_old ‖ π_θ) between the policies at two parameter vectors. */
export const policyKl = (old: Vec2, theta: Vec2) => item(relativeEntropy(policyOf(old), policyOf(theta)))

/**
 * The Fisher information matrix of the policy at θ: the Hessian of θ' ↦ KL(π_θ ‖ π_θ') at θ' = θ, by forward over
 * reverse autodiff.
 */
export function fisherMatrix(theta: Vec2): number[][] {
  const p = tensor(policyOf(theta))
  return toArray(hessian((t: Value) => relativeEntropy(p, probsOf(t)))(tensor(theta))) as number[][]
}

/** The natural gradient F(θ)⁻¹ ∇J(θ). */
export function naturalDirection(theta: Vec2, rewards: readonly number[]): Vec2 {
  const d = toArray(naturalGradientDirection(fisherMatrix(theta), rewardGradient(theta, rewards), 1e-10)) as number[]
  return [d[0], d[1]]
}

/** One ascent path: the parameters and expected reward after each of `steps` steps of size η. */
export interface AscentPath {
  readonly theta: Vec2[]
  readonly reward: number[]
}

/** Gradient ascent from θ₀ along ∇J (`vanilla`) or F⁻¹∇J (`natural`), with step size η. */
export function ascentPath(
  start: Vec2,
  rewards: readonly number[],
  kind: 'vanilla' | 'natural',
  eta: number,
  steps: number,
): AscentPath {
  const theta: Vec2[] = [start]
  const reward = [expectedReward(start, rewards)]
  let t = start
  for (let k = 0; k < steps; k++) {
    const d = kind === 'natural' ? naturalDirection(t, rewards) : rewardGradient(t, rewards)
    t = [t[0] + eta * d[0], t[1] + eta * d[1]]
    theta.push(t)
    reward.push(expectedReward(t, rewards))
  }
  return { theta, reward }
}

/** The points of the quadratic trust region ½ Δᵀ F Δ = δ around θ, as a closed curve. */
export function klEllipse(theta: Vec2, fisher: number[][], delta: number, n = 120): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  for (let i = 0; i <= n; i++) {
    const phi = (2 * Math.PI * i) / n
    const u: Vec2 = [Math.cos(phi), Math.sin(phi)]
    // Scale the unit direction u so that ½ (s u)ᵀ F (s u) = δ.
    const q = u[0] * (fisher[0][0] * u[0] + fisher[0][1] * u[1]) + u[1] * (fisher[1][0] * u[0] + fisher[1][1] * u[1])
    const s = Math.sqrt((2 * delta) / q)
    x.push(theta[0] + s * u[0])
    y.push(theta[1] + s * u[1])
  }
  return { x, y }
}

/** One frame of a TRPO update, for the figure's player. */
export interface TrpoFrame {
  readonly label: string
  /** The proposed parameters, if the frame proposes one. */
  readonly point?: Vec2
  /** Exact KL(π_old ‖ π_point) and the surrogate improvement at the point. */
  readonly kl?: number
  readonly improvement?: number
  readonly accepted?: boolean
}

/** A whole TRPO update from θ_old: the gradient, the two CG iterates, the full step and the line search. */
export interface TrpoTrace {
  readonly gradient: Vec2
  readonly fisher: number[][]
  /** The CG solution x ≈ F⁻¹g and the step size β = √(2δ / xᵀFx). */
  readonly direction: Vec2
  readonly stepSize: number
  readonly frames: TrpoFrame[]
  /** The accepted parameters (θ_old when every trial fails). */
  readonly accepted: Vec2
  /** The backtracking fraction of the full step that was accepted (0 when none). */
  readonly fraction: number
}

/** One TRPO update on the bandit: `trpoStep` with one and two CG iterations, then a backtracking line search. */
export function trpoTrace(old: Vec2, rewards: readonly number[], delta: number, shrink = 0.8, trials = 10): TrpoTrace {
  const g = rewardGradient(old, rewards)
  const fisher = fisherMatrix(old)
  const fvp = (v: readonly number[]) => [
    fisher[0][0] * v[0] + fisher[0][1] * v[1],
    fisher[1][0] * v[0] + fisher[1][1] * v[1],
  ]
  const j0 = expectedReward(old, rewards)
  const at = (step: readonly number[], scale: number): Vec2 => [old[0] + scale * step[0], old[1] + scale * step[1]]
  const describe = (point: Vec2) => ({ kl: policyKl(old, point), improvement: expectedReward(point, rewards) - j0 })

  const first = trpoStep(fvp, g, { maxKl: delta, damping: 0, cgIterations: 1 })
  const second = trpoStep(fvp, g, { maxKl: delta, damping: 0, cgIterations: 2 })
  const frames: TrpoFrame[] = [{ label: 'old policy and the KL trust region' }]
  const p1 = at(first.step, 1)
  frames.push({ label: 'CG iteration 1: the gradient direction', point: p1, ...describe(p1) })
  const p2 = at(second.step, 1)
  frames.push({ label: 'CG iteration 2: the natural gradient, scaled to the ellipse', point: p2, ...describe(p2) })

  const search = trpoLineSearch(old, second.step, {
    surrogate: (theta) => expectedReward([theta[0], theta[1]], rewards),
    kl: (theta) => policyKl(old, [theta[0], theta[1]]),
    maxKl: delta,
    shrink,
    maxSteps: trials,
    baseline: j0,
  })
  for (const trial of search.trials)
    frames.push({
      label: `line search: ${formatFraction(trial.fraction)} of the step`,
      point: at(second.step, trial.fraction),
      kl: trial.kl,
      improvement: trial.improvement,
      accepted: trial.accepted,
    })
  const accepted: Vec2 = [search.theta[0], search.theta[1]]
  const fraction = search.fraction
  return {
    gradient: g,
    fisher,
    direction: [second.direction[0], second.direction[1]],
    stepSize: second.stepSize,
    frames,
    accepted,
    fraction,
  }
}

const formatFraction = (f: number) => (f === 1 ? 'all' : f.toFixed(3))
