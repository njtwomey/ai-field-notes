/**
 * The bandit convex optimisation study of the figure, run in the stage worker: quadratic losses (x - c_t)^2 on
 * [-1, 1], one-point bandit gradient descent (`banditGradientDescent`, the sub-chapter's stand-in on the engine's
 * `onlineGradientDescent`) averaged over repeated runs, beside full-information gradient descent run by the engine's
 * `runOnline`; and the bandit regret over a grid of exploration radii.
 */
import { onlineGradientDescent } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { square, sub, sum, toFlat, type Value } from 'omai-engine/tensor'
import { banditGradientDescent } from '../_shared/bandit'
import { regretTrace } from '../_shared/online'

export interface BanditInput {
  readonly delta: number
  readonly eta: number
  readonly rounds: number
  readonly centre: number
  readonly spread: number
  readonly repeats: number
  readonly seed: number
}

export interface BanditResult {
  readonly targets: number[]
  readonly comparator: number
  /** Centres x_t and plays y_t of the first bandit run. */
  readonly centres: number[]
  readonly plays: number[]
  /** One-point estimates of the first run. */
  readonly estimates: number[]
  /** Mean regret over the repeated bandit runs, and the full-information regret. */
  readonly banditRegret: number[]
  readonly fullRegret: number[]
  readonly fullPlays: number[]
}

export interface BanditSweep {
  readonly deltas: number[]
  readonly regret: number[]
}

/** Targets c_t = centre + spread * normal, and the best fixed point, their mean clipped to [-1, 1]. */
function targetsOf(input: BanditInput) {
  const e = toFlat(new Generator(keyFromPath(input.seed, 31)).normal([input.rounds]))
  const targets = Array.from({ length: input.rounds }, (_, t) => input.centre + input.spread * (e[t] ?? 0))
  const mean = targets.reduce((a, c) => a + c, 0) / Math.max(1, targets.length)
  return { targets, comparator: Math.max(-1, Math.min(1, mean)) }
}

/** The mean bandit regret curve over the repeats (runs keyed by the repeat index). */
function meanBanditRegret(input: BanditInput, targets: number[], comparator: number) {
  const loss = (t: number, y: readonly number[]) => ((y[0] ?? 0) - (targets[t] ?? 0)) ** 2
  const mean = new Array<number>(input.rounds).fill(0)
  let first: ReturnType<typeof banditGradientDescent> | undefined
  for (let r = 0; r < input.repeats; r++) {
    const run = banditGradientDescent(loss, 1, {
      delta: input.delta,
      learningRate: input.eta,
      radius: 1,
      rounds: input.rounds,
      seed: 1000 * input.seed + r,
    })
    if (r === 0) first = run
    let cum = 0
    run.paid.forEach((p, t) => {
      cum += p - ((targets[t] ?? 0) - comparator) ** 2
      mean[t] = (mean[t] ?? 0) + cum / input.repeats
    })
  }
  return { mean, first }
}

/** Runs the repeated bandit learner and the full-information baseline. */
export function banditStudy(input: BanditInput): BanditResult {
  const { targets, comparator } = targetsOf(input)
  const { mean, first } = meanBanditRegret(input, targets, comparator)
  const losses = targets.map((c) => (x: Value) => sum(square(sub(x, c))))
  // Full information: D = 2 and G = 4 on [-1, 1], so the anytime steps are D / (G sqrt t).
  const full = regretTrace(onlineGradientDescent({ learningRate: (t) => 0.5 / Math.sqrt(t), radius: 1 }), losses, 1, [
    comparator,
  ])
  return {
    targets,
    comparator,
    centres: first ? first.centres.map((c) => c[0] ?? 0) : [],
    plays: first ? first.plays.map((c) => c[0] ?? 0) : [],
    estimates: first ? first.estimates.map((c) => c[0] ?? 0) : [],
    banditRegret: mean,
    fullRegret: full.regret,
    fullPlays: full.plays.map((p) => p[0] ?? 0),
  }
}

const DELTAS = Array.from({ length: 13 }, (_, k) => Math.pow(10, -2 + (1.9 * k) / 12))

/** Final mean bandit regret for 13 exploration radii from 0.01 to 0.8 (the input's own delta is ignored). */
export function banditSweep(input: BanditInput, progress: (fraction: number) => void): BanditSweep {
  const { targets, comparator } = targetsOf(input)
  const regret = DELTAS.map((delta, i) => {
    const { mean } = meanBanditRegret({ ...input, delta }, targets, comparator)
    progress((i + 1) / DELTAS.length)
    return mean[mean.length - 1] ?? 0
  })
  return { deltas: DELTAS, regret }
}
