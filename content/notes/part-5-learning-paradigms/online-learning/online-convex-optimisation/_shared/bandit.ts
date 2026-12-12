/**
 * Bandit gradient descent with one-point gradient estimates (Flaxman, Kalai and McMahan 2005): online gradient descent
 * that sees only the loss value at the point it plays. It stands in for a bandit convex optimisation learner that
 * omai-engine lacks (OMAI_ENGINE_GAPS.md, online-convex-optimisation-1: `banditGradientDescent`); the gradient step and
 * the projection are the engine's `onlineGradientDescent`, the random directions the engine's `Generator`.
 */
import { onlineGradientDescent } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** Options of {@link banditGradientDescent}. */
export interface BanditOptions {
  /** The exploration radius delta. */
  readonly delta: number
  /** The step size eta of the gradient step on the estimates. */
  readonly learningRate: number
  /** The decision set is the ball of this radius; the centres stay in the ball of radius (radius - delta). */
  readonly radius: number
  readonly rounds: number
  readonly seed: number
}

/** The record of one bandit run. */
export interface BanditRun {
  /** The centre x_t of each round. */
  readonly centres: number[][]
  /** The point y_t = x_t + delta u_t actually played. */
  readonly plays: number[][]
  /** The one-point estimate (d / delta) f_t(y_t) u_t. */
  readonly estimates: number[][]
  /** The loss f_t(y_t) paid, the only feedback. */
  readonly paid: number[]
}

/**
 * Runs one-point bandit gradient descent: play y_t = x_t + delta u_t with u_t uniform on the unit sphere, observe
 * f_t(y_t), form g_t = (d / delta) f_t(y_t) u_t, an unbiased gradient of the smoothed loss at x_t, and step
 * x_(t+1) = P(x_t - eta g_t) onto the shrunk ball, so that every y_t stays in the decision set.
 *
 * @param loss - The loss of round t (from 0) at a point; only its value is used.
 * @param dim - The dimension d.
 * @param options - delta, eta, radius, rounds and seed.
 * @returns Centres, plays, estimates and losses paid.
 */
export function banditGradientDescent(
  loss: (t: number, y: readonly number[]) => number,
  dim: number,
  options: BanditOptions,
): BanditRun {
  const { delta, learningRate, radius, rounds, seed } = options
  const learner = onlineGradientDescent({ learningRate, radius: Math.max(0, radius - delta) })
  const directions = toFlat(new Generator(keyFromPath(seed, 21)).normal([rounds, dim]))
  let state = learner.init(dim)
  const centres: number[][] = []
  const plays: number[][] = []
  const estimates: number[][] = []
  const paid: number[] = []
  for (let t = 0; t < rounds; t++) {
    const x = Array.from(learner.play(state))
    const raw = Array.from({ length: dim }, (_, i) => directions[t * dim + i] ?? 0)
    const n = Math.hypot(...raw) || 1
    const u = raw.map((v) => v / n)
    const y = x.map((v, i) => v + delta * (u[i] ?? 0))
    const value = loss(t, y)
    const g = u.map((v) => ((dim * value) / delta) * v)
    centres.push(x)
    plays.push(y)
    estimates.push(g)
    paid.push(value)
    state = learner.update(state, Float64Array.from(g), t + 1)
  }
  return { centres, plays, estimates, paid }
}
