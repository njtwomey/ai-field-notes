/**
 * Shared compute for the online-convex-optimisation figures: seeded loss streams with their comparators in hindsight,
 * and the regret record of an omai-engine online learner as plain arrays. The learners themselves come from
 * `omai-engine/optim` (`onlineGradientDescent`, `onlineAdagrad`, `onlineNewtonStep`, `ftrl`,
 * `exponentiatedGradient`); `coin-betting.ts` and `bandit.ts` stand in for the two the engine lacks.
 */
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { hindsightComparator, linearLosses, runOnline, type OnlineLearner, type OnlineLoss } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { linearModel } from 'omai-engine/linear'
import { median } from 'omai-engine/stats'
import { abs, dot, fromStorage, norm, square, sub, sum, toFlat, type Value } from 'omai-engine/tensor'

/** The regret record of one run, as plain arrays (structured-cloneable for the stage worker). */
export interface RegretRun {
  /** Regret after each round t = 1..T against the comparator. */
  readonly regret: number[]
  /** The point played in each round, T rows of dim numbers. */
  readonly plays: number[][]
  readonly cumulativeLoss: number
  readonly comparatorLoss: number
}

/**
 * Runs an engine learner over the losses with `runOnline` and returns its regret record as plain arrays.
 *
 * @param learner - An omai-engine online learner.
 * @param losses - One loss per round.
 * @param dim - The dimension of the plays.
 * @param comparator - The fixed comparator u; omit it with `experts` to compare with the best expert.
 * @param experts - Linear losses over experts: regret against the best expert so far.
 * @returns The regret record.
 */
export function regretTrace<S>(
  learner: OnlineLearner<S>,
  losses: readonly OnlineLoss[],
  dim: number,
  comparator?: readonly number[],
  experts = false,
): RegretRun {
  const r = runOnline(learner, losses, {
    dim,
    ...(comparator === undefined ? {} : { comparator: [...comparator] }),
    ...(experts ? { experts: true } : {}),
  })
  const flat = toFlat(r.plays)
  const plays = Array.from({ length: losses.length }, (_, t) => Array.from(flat.slice(t * dim, (t + 1) * dim)))
  return {
    regret: Array.from(toFlat(r.regret)),
    plays,
    cumulativeLoss: r.cumulativeLoss,
    comparatorLoss: r.comparatorLoss,
  }
}

const vector = (values: ArrayLike<number>): Value => fromStorage(Float64Array.from(values), [values.length], 'float64')

/** Rows of a [rows, cols] engine draw as plain arrays. */
function rowsOf(flat: ArrayLike<number>, rows: number, cols: number): number[][] {
  return Array.from({ length: rows }, (_, t) => Array.from({ length: cols }, (_, j) => flat[t * cols + j] ?? 0))
}

// ---------------------------------------------------------------------------------------------------------------- disc

/** Options of {@link distanceStream}. */
export interface DistanceStreamOptions {
  readonly rounds: number
  /** Centre of the cloud the targets come from; a second centre takes over halfway when given. */
  readonly centres: readonly (readonly [number, number])[]
  /** Standard deviation of each target around its centre. */
  readonly spread: number
  readonly seed: number
}

/** Targets z_t in the plane and the 1-Lipschitz losses f_t(w) = |w - z_t|, with the comparator in hindsight. */
export interface DistanceStream {
  readonly targets: number[][]
  readonly losses: OnlineLoss[]
  /** The geometric median of the targets: the best fixed point in hindsight. */
  readonly comparator: number[]
}

/**
 * Distance losses on the plane: f_t(w) = |w - z_t|_2 with z_t drawn around one centre (or two, switching halfway).
 * Every f_t is convex with gradients of norm 1, so G = 1. The comparator is the geometric median of the targets,
 * found by the engine's `hindsightComparator` (L-BFGS on the summed loss).
 *
 * @param options - Rounds, centres, spread and seed.
 * @returns Targets, losses and comparator.
 */
export function distanceStream(options: DistanceStreamOptions): DistanceStream {
  const { rounds, centres, spread, seed } = options
  const noise = toFlat(new Generator(keyFromPath(seed, 11)).normal([rounds, 2]))
  const targets = Array.from({ length: rounds }, (_, t) => {
    const c = centres[centres.length > 1 && t >= rounds / 2 ? 1 : 0] ?? [0, 0]
    return [c[0] + spread * (noise[2 * t] ?? 0), c[1] + spread * (noise[2 * t + 1] ?? 0)]
  })
  const losses = targets.map((z) => {
    const zt = vector(z)
    return (w: Value) => norm(sub(w, zt))
  })
  const comparator = Array.from(toFlat(hindsightComparator(losses, 2).point))
  return { targets, losses, comparator }
}

// -------------------------------------------------------------------------------------------------- sparse gradients

/** Options of {@link sparseSignStream}. */
export interface SparseSignOptions {
  readonly dim: number
  readonly rounds: number
  /** Feature i (from 1) is active with probability i^(-exponent): 0 is dense, 2 is very sparse. */
  readonly exponent: number
  /** Probability that an active gradient coordinate is -1 rather than +1. */
  readonly pull: number
  readonly seed: number
}

/** Linear losses with sparse sign gradients on the box [-1, 1]^d. */
export interface SparseSignStream {
  /** The T x d gradients, entries in {-1, 0, 1}. */
  readonly gradients: number[][]
  readonly losses: OnlineLoss[]
  /** The best corner of the box in hindsight, u_i = -sign(sum_t g_t,i). */
  readonly comparator: number[]
  /** Rounds in which each feature was active. */
  readonly counts: number[]
}

/**
 * Linear losses f_t(w) = <g_t, w> whose gradient coordinate i is active with probability i^(-exponent) and then -1
 * with probability `pull`, +1 otherwise. On the box the best fixed point is a corner, read off the summed gradients.
 *
 * @param options - Dimension, rounds, sparsity exponent, sign pull and seed.
 * @returns The gradients, losses, comparator and activity counts.
 */
export function sparseSignStream(options: SparseSignOptions): SparseSignStream {
  const { dim, rounds, exponent, pull, seed } = options
  const gen = new Generator(keyFromPath(seed, 12))
  const active = toFlat(gen.uniform([rounds, dim]))
  const sign = toFlat(gen.uniform([rounds, dim]))
  const gradients = Array.from({ length: rounds }, (_, t) =>
    Array.from({ length: dim }, (_, i) => {
      const k = t * dim + i
      if ((active[k] ?? 1) >= Math.pow(i + 1, -exponent)) return 0
      return (sign[k] ?? 0) < pull ? -1 : 1
    }),
  )
  const totals = new Array<number>(dim).fill(0)
  const counts = new Array<number>(dim).fill(0)
  for (const g of gradients)
    g.forEach((v, i) => {
      totals[i] = (totals[i] ?? 0) + v
      if (v !== 0) counts[i] = (counts[i] ?? 0) + 1
    })
  return { gradients, losses: linearLosses(gradients), comparator: totals.map((s) => -Math.sign(s)), counts }
}

// ---------------------------------------------------------------------------------------------- squared regression

/** Options of {@link regressionStream}. */
export interface RegressionStreamOptions {
  readonly dim: number
  readonly rounds: number
  /** Standard deviation of the label noise. */
  readonly noise: number
  readonly seed: number
}

/** Squared losses (<w, x_t> - y_t)^2 with |x_t| <= 1 and |y_t| <= 1, for plays in the unit ball. */
export interface RegressionStream {
  readonly losses: OnlineLoss[]
  /** The least-squares point in hindsight, from the engine's gaussian `linearModel` (inside the unit ball here). */
  readonly comparator: number[]
  /** The weights that generated the labels. */
  readonly truth: number[]
}

/**
 * Online least squares: x_t uniform on the unit sphere, y_t = <w*, x_t> + noise clipped to [-1, 1], |w*| = 0.8. On the
 * unit ball |<w, x> - y| <= 2, so each loss is 1/8-exp-concave with gradients of norm at most 4.
 *
 * @param options - Dimension, rounds, noise and seed.
 * @returns Losses, comparator and generating weights.
 */
export function regressionStream(options: RegressionStreamOptions): RegressionStream {
  const { dim, rounds, noise, seed } = options
  const gen = new Generator(keyFromPath(seed, 13))
  const w = Array.from(toFlat(gen.normal([dim])))
  const wNorm = Math.hypot(...w)
  const truth = w.map((v) => (0.8 * v) / wNorm)
  const xs = rowsOf(toFlat(gen.normal([rounds, dim])), rounds, dim).map((x) => {
    const n = Math.hypot(...x)
    return x.map((v) => v / n)
  })
  const eps = toFlat(gen.normal([rounds]))
  const ys = xs.map((x, t) =>
    Math.max(-1, Math.min(1, x.reduce((a, v, i) => a + v * (truth[i] ?? 0), 0) + noise * (eps[t] ?? 0))),
  )
  const losses = xs.map((x, t) => {
    const xt = vector(x)
    const y = ys[t] ?? 0
    return (wv: Value) => square(sub(dot(wv, xt), y))
  })
  const fit = linearModel({ family: 'gaussian', alpha: 0, fitIntercept: false }).fit({ x: xs, y: ys })
  return { losses, comparator: [...fit.params.coef], truth }
}

// ------------------------------------------------------------------------------------------------- logistic stream

/** Options of {@link logisticStream}. */
export interface LogisticStreamOptions {
  readonly dim: number
  readonly rounds: number
  /** Feature i (from 1) is active with probability max(0.01, i^(-sparsity)). */
  readonly sparsity: number
  /** The generating weights turn through this many quarter turns over the stream (0: stationary). */
  readonly drift: number
  readonly seed: number
}

/** Logistic losses on sparse binary features, with the best fixed weight vector in hindsight. */
export interface LogisticStream {
  readonly losses: OnlineLoss[]
  readonly comparator: number[]
  /** Fraction of rounds in which each feature is active. */
  readonly activity: number[]
}

/**
 * Logistic regression as a stream: feature i (from 1) is active with probability r_i = max(0.01, i^(-sparsity)) and
 * then +1 or -1 with equal chance. Rare features carry larger weights, as rare words do in text: the generating
 * weights are 0.7 z_i / sqrt(r_i) with z_i standard normal. The label is 1 with probability sigmoid(<w*_t, x_t>), where
 * w*_t turns from a to b as the stream goes on (`drift` quarter turns). The loss is the engine's
 * `binaryCrossEntropyWithLogits`; the comparator is the engine's logistic `linearModel` fitted to the whole stream
 * (penalty 1e-4, no intercept).
 *
 * @param options - Dimension, rounds, sparsity, drift and seed.
 * @returns Losses, comparator and feature activity.
 */
export function logisticStream(options: LogisticStreamOptions): LogisticStream {
  const { dim, rounds, sparsity, drift, seed } = options
  const gen = new Generator(keyFromPath(seed, 14))
  const rate = Array.from({ length: dim }, (_, i) => Math.max(0.01, Math.pow(i + 1, -sparsity)))
  // Rare features carry larger weights, as rare words do in text: weight scale proportional to rate^(-1/2).
  const a = Array.from(toFlat(gen.normal([dim])), (v, i) => v / Math.sqrt(rate[i] ?? 1))
  const bRaw = Array.from(toFlat(gen.normal([dim])), (v, i) => v / Math.sqrt(rate[i] ?? 1))
  const ua = a.map((v) => 0.7 * v)
  const ub = bRaw.map((v) => 0.7 * v)
  const on = toFlat(gen.uniform([rounds, dim]))
  const sign = toFlat(gen.uniform([rounds, dim]))
  const coin = toFlat(gen.uniform([rounds]))
  const activity = new Array<number>(dim).fill(0)
  const xs: number[][] = []
  const ys: number[] = []
  for (let t = 0; t < rounds; t++) {
    const angle = (drift * Math.PI * t) / (2 * Math.max(1, rounds - 1))
    const x: number[] = Array.from({ length: dim }, (_, i) =>
      (on[t * dim + i] ?? 1) < (rate[i] ?? 0) ? ((sign[t * dim + i] ?? 0) < 0.5 ? -1 : 1) : 0,
    )
    x.forEach((v, i) => (activity[i] = (activity[i] ?? 0) + Math.abs(v) / rounds))
    const logit = x.reduce((s, v, i) => s + v * (Math.cos(angle) * (ua[i] ?? 0) + Math.sin(angle) * (ub[i] ?? 0)), 0)
    xs.push(x)
    ys.push((coin[t] ?? 1) < 1 / (1 + Math.exp(-logit)) ? 1 : 0)
  }
  const losses = xs.map((x, t) => {
    const xt = vector(x)
    return (w: Value) => binaryCrossEntropyWithLogits(dot(w, xt), ys[t] ?? 0)
  })
  const fit = linearModel({ family: 'binomial', alpha: 1e-4, fitIntercept: false }).fit({ x: xs, y: ys })
  return { losses, comparator: [...fit.params.coef], activity }
}

// -------------------------------------------------------------------------------------------------------- simplex

/** Options of {@link expertLosses}. */
export interface ExpertLossOptions {
  readonly experts: number
  readonly rounds: number
  /** How much smaller the best expert's mean loss is than the others' (0.5). */
  readonly gap: number
  /** The best expert changes from expert 1 to expert 2 halfway through. */
  readonly switching: boolean
  readonly seed: number
}

/**
 * Bernoulli expert losses in {0, 1}: the best expert has mean 0.5 - gap, the others 0.5. A [T, N] matrix, rows as
 * plain arrays; `linearLosses` turns it into the rounds of an online problem on the simplex.
 *
 * @param options - Experts, rounds, gap, switching and seed.
 * @returns The loss matrix.
 */
export function expertLosses(options: ExpertLossOptions): number[][] {
  const { experts, rounds, gap, switching, seed } = options
  const u = toFlat(new Generator(keyFromPath(seed, 15)).uniform([rounds, experts]))
  return Array.from({ length: rounds }, (_, t) => {
    const best = switching && t >= rounds / 2 ? 1 : 0
    return Array.from({ length: experts }, (_, i) =>
      (u[t * experts + i] ?? 1) < (i === best ? 0.5 - gap : 0.5) ? 1 : 0,
    )
  })
}

// ------------------------------------------------------------------------------------------------- absolute loss

/** Options of {@link absoluteStream}. */
export interface AbsoluteStreamOptions {
  readonly rounds: number
  /** Centre of the targets: the comparator sits near it. */
  readonly target: number
  /** Standard deviation of the targets around it. */
  readonly spread: number
  readonly seed: number
}

/** One-dimensional absolute losses |w - z_t| on the whole real line. */
export interface AbsoluteStream {
  readonly targets: number[]
  readonly losses: OnlineLoss[]
  /** The median of the targets, the best fixed point. */
  readonly comparator: number
}

/**
 * Absolute losses f_t(w) = |w - z_t| on the real line with z_t = target + spread * normal: gradients in {-1, +1}, so
 * G = 1, and no bounded domain. The comparator is the engine's `median` of the targets.
 *
 * @param options - Rounds, target, spread and seed.
 * @returns Targets, losses and the comparator.
 */
export function absoluteStream(options: AbsoluteStreamOptions): AbsoluteStream {
  const { rounds, target, spread, seed } = options
  const e = toFlat(new Generator(keyFromPath(seed, 16)).normal([rounds]))
  const targets = Array.from({ length: rounds }, (_, t) => target + spread * (e[t] ?? 0))
  const losses = targets.map((z) => (w: Value) => sum(abs(sub(w, z))))
  return { targets, losses, comparator: median(targets) }
}
