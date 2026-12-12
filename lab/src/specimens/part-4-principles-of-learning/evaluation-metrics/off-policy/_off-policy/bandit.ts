/**
 * A contextual bandit with known truth for the off-policy pages, composed from omai-engine's random keys and its
 * off-policy estimators (a figure-specific simulator, gap DS-1). Contexts are standard normal; the mean reward is
 * μ(x, a) = σ(xᵀθ_a + b_a) with θ_a ~ N(0, I) and b_a ~ N(0, 0.5²); the logging policy is a softmax of a second,
 * unrelated linear score (sharpness β₀) mixed with ε uniform exploration; the target is softmax(β μ(x, ·)); the reward
 * model perturbs μ's logits by N(0, modelError²) noise and a constant bias. The law is aifn-methods' `banditProblem`;
 * the draws are omai's, so seeded numbers differ from the aifn page.
 */
import { directMethod, doublyRobust, importanceWeights, type LoggedBandit } from 'omai-engine/rl'
import { type Key, normal, split, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** The knobs of {@link banditProblem}. */
export interface BanditOptions {
  /** Rounds n (default 1000). */
  readonly n?: number
  /** Actions K (default 5). */
  readonly actions?: number
  /** Context features d (default 3). */
  readonly features?: number
  /** Sharpness β₀ of the logging policy's softmax (default 1). */
  readonly loggingSharpness?: number
  /** Share ε of uniform exploration mixed into the logging policy (default 0.05). */
  readonly exploration?: number
  /** Sharpness β of the target policy's softmax of μ (default 8). */
  readonly targetSharpness?: number
  /** Standard deviation of the reward model's logit error (default 0.5). */
  readonly modelError?: number
  /** Constant shift of the reward model's logits (default 0). */
  readonly modelBias?: number
}

/** A contextual bandit with its truth: every row is one round, every column one action. */
export interface BanditProblem {
  /** μ(x_i, a), n × K. */
  readonly meanRewards: readonly number[][]
  /** π₀(a | x_i), n × K. */
  readonly logging: readonly number[][]
  /** π(a | x_i), n × K. */
  readonly target: readonly number[][]
  /** The reward model q̂(x_i, a), n × K. */
  readonly rewardModel: readonly number[][]
  /** The target's value on these contexts, (1/n) Σ_i Σ_a π(a | x_i) μ(x_i, a). */
  readonly trueValue: number
  /** The logging policy's value on these contexts. */
  readonly loggingValue: number
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))

/** softmax(β s) of one row, shifted by its maximum for stability. */
function softmaxRow(s: readonly number[], beta: number): number[] {
  const m = Math.max(...s.map((v) => beta * v))
  const e = s.map((v) => Math.exp(beta * v - m))
  const z = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / z)
}

/**
 * A contextual bandit drawn from the key: contexts, reward weights, reward biases, logging weights and model errors
 * each from their own split of it.
 */
export function banditProblem(k: Key, options: BanditOptions = {}): BanditProblem {
  const {
    n = 1000,
    actions: K = 5,
    features: d = 3,
    loggingSharpness = 1,
    exploration = 0.05,
    targetSharpness = 8,
    modelError = 0.5,
    modelBias = 0,
  } = options
  const [kx, kTheta, kBias, kPhi, kErr] = split(k, 5)
  const draw = (kk: Key, count: number, sd = 1) => toFlat(normal(kk, [count], { scale: sd }))
  const x = draw(kx, n * d)
  const theta = draw(kTheta, d * K)
  const bias = draw(kBias, K, 0.5)
  const phi = draw(kPhi, d * K)
  const err = modelError > 0 ? draw(kErr, n * K, modelError) : new Array<number>(n * K).fill(0)
  const meanRewards: number[][] = []
  const logging: number[][] = []
  const target: number[][] = []
  const rewardModel: number[][] = []
  let trueValue = 0
  let loggingValue = 0
  for (let i = 0; i < n; i++) {
    const z = Array.from({ length: K }, (_, a) => {
      let v = bias[a]
      for (let j = 0; j < d; j++) v += x[i * d + j] * theta[j * K + a]
      return v
    })
    const score = Array.from({ length: K }, (_, a) => {
      let u = 0
      for (let j = 0; j < d; j++) u += x[i * d + j] * phi[j * K + a]
      return u
    })
    const mu = z.map(sigmoid)
    const p0 = softmaxRow(score, loggingSharpness).map((p) => (1 - exploration) * p + exploration / K)
    const pi = softmaxRow(mu, targetSharpness)
    meanRewards.push(mu)
    logging.push(p0)
    target.push(pi)
    rewardModel.push(z.map((v, a) => sigmoid(v + err[i * K + a] + modelBias)))
    for (let a = 0; a < K; a++) {
      trueValue += pi[a] * mu[a]
      loggingValue += p0[a] * mu[a]
    }
  }
  return { meanRewards, logging, target, rewardModel, trueValue: trueValue / n, loggingValue: loggingValue / n }
}

/**
 * One log of the problem as omai's logged-bandit record (the context of round i is i): a_i ~ π₀(· | x_i) by inverse
 * CDF of a uniform from the key's first split, r_i ~ Bernoulli(μ(x_i, a_i)) from its second.
 */
export function logBandit(k: Key, problem: BanditProblem): LoggedBandit<number> {
  const n = problem.logging.length
  const [kActions, kRewards] = split(k, 2)
  const ua = toFlat(uniform(kActions, [n]))
  const ur = toFlat(uniform(kRewards, [n]))
  const actions: number[] = []
  const propensities: number[] = []
  const rewards: number[] = []
  problem.logging.forEach((row, i) => {
    let a = 0
    let c = row[0]
    while (a < row.length - 1 && ua[i] >= c) c += row[++a]
    actions.push(a)
    propensities.push(row[a])
    rewards.push(ur[i] < problem.meanRewards[i][a] ? 1 : 0)
  })
  return { contexts: actions.map((_, i) => i), actions, rewards, propensities }
}

/**
 * Switch-DR (Wang, Agarwal and Dudík, 2017): a round whose importance weight is at most τ is estimated doubly robustly
 * and one whose weight is larger by the reward model alone, V̂ = (1/n) Σ_i [Σ_a π(a | x_i) q̂(x_i, a) + 1{w_i ≤ τ}
 * w_i (r_i − q̂(x_i, a_i))]. Composed from omai's doublyRobust on the rounds kept and directMethod on the rest (gap
 * RP-3, not yet in the engine), weighted by their counts.
 */
export function switchDoublyRobust(
  log: LoggedBandit<number>,
  target: (i: number) => readonly number[],
  model: (i: number, a: number) => number,
  tau: number,
): number {
  const w = importanceWeights(log, target)
  const subset = (keep: (i: number) => boolean): LoggedBandit<number> => {
    const idx = w.flatMap((_, i) => (keep(i) ? [i] : []))
    return {
      contexts: idx.map((i) => log.contexts[i]),
      actions: idx.map((i) => log.actions[i]),
      rewards: idx.map((i) => log.rewards[i]),
      propensities: idx.map((i) => log.propensities[i]),
    }
  }
  const kept = subset((i) => w[i] <= tau)
  const switched = subset((i) => w[i] > tau)
  const n = w.length
  const part = (L: LoggedBandit<number>, f: (L: LoggedBandit<number>) => number) =>
    L.actions.length === 0 ? 0 : (L.actions.length / n) * f(L)
  return (
    part(kept, (L) => doublyRobust(L, target, model).value) +
    part(switched, (L) => directMethod(L, target, model).value)
  )
}

/** The problem's target policy and reward model as omai's per-context functions (the context of round i is i). */
export function policiesOf(p: BanditProblem) {
  return {
    target: (i: number): readonly number[] => p.target[i] ?? [],
    model: (i: number, a: number): number => p.rewardModel[i]?.[a] ?? 0,
  }
}
