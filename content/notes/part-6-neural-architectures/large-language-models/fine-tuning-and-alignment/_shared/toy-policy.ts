/**
 * A toy policy for the post-training figures: one prompt (or several prompts sharing one policy), K candidate responses
 * with fixed features φ_k, and the softmax policy π_θ(k) ∝ exp(θᵀφ_k). Composed from omai-engine calls: the
 * preference losses (`dpo` with and without label smoothing, `ipo`, `simpo`, `orpo`, `kto`, and a hinge on the margin
 * built from `relu`), `valueAndGrad`, Adam or SGD, and the exact entropy and KL divergence.
 * The starting policy is the reference of DPO and of GRPO's KL penalty.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { entropy, relativeEntropy } from 'omai-engine/information'
import { dpo, ipo, kto, orpo, simpo } from 'omai-engine/losses'
import { adam, applyUpdates, sgd, type GradientTransformation } from 'omai-engine/optim'
import { categorical, keyFromPath, uniform } from 'omai-engine/random'
import {
  add,
  clip,
  concat,
  dot,
  exp,
  item,
  logSoftmax,
  matmul,
  maximum,
  minimum,
  mul,
  neg,
  relu,
  sliceAxis,
  sub,
  sum,
  tensor,
  toFlat,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'

export type Optimiser = 'adam' | 'sgd'

/** The optimiser of the toy runs: Adam (0.9, 0.999, 1e-8) or plain SGD at the given step size. */
const optimiserOf = (optimiser: Optimiser, learningRate: number): GradientTransformation<unknown[]> =>
  optimiser === 'adam' ? adam({ learningRate }) : sgd({ learningRate })

/** H(p) and KL(p ‖ q) in nats. */
const entropyAndKl = (p: readonly number[], q: readonly number[]) => ({
  entropy: item(entropy(p)),
  kl: item(relativeEntropy(p, q)),
})

/** One step of `preferenceTrace`, with TRL's names for the DPO statistics. */
export interface PreferenceSnapshot {
  readonly step: number
  /** The policy's probabilities of the K responses. */
  readonly probs: number[]
  /** The loss at the snapshot's parameters. */
  readonly loss: number
  /** logps/chosen. */
  readonly logpChosen: number
  /** logps/rejected. */
  readonly logpRejected: number
  /** rewards/margins: β(ρ_w − ρ_l), ρ the log-ratio to the reference. */
  readonly margin: number
  /** rewards/accuracies: 1 when the implicit reward favours the chosen response. */
  readonly accuracy: number
  /** KL(π_θ ‖ π_ref), exact. */
  readonly kl: number
  /** H(π_θ) in nats. */
  readonly entropy: number
}

/**
 * The losses of `preferenceTrace`: DPO, conservative DPO (label smoothing), IPO, the hinge max(0, 1 − β h) on the
 * difference h of log-ratios (SLiC's loss in the reference-relative form), SimPO (γ = 0), ORPO (its NLL term included)
 * and KTO with the chosen response desirable and the rejected one undesirable.
 */
export type PreferenceLoss = 'dpo' | 'cdpo' | 'ipo' | 'hinge' | 'simpo' | 'orpo' | 'kto'

/** Options of `preferenceTrace`: one preference pair and the run. */
export interface PreferenceOptions {
  readonly chosen: number
  readonly rejected: number
  /** DPO's β (also cDPO's, the hinge's and KTO's); IPO's τ; SimPO's reward scale (with γ = 0); ORPO's λ. */
  readonly beta: number
  readonly loss: PreferenceLoss
  /** cDPO's label-smoothing ε, the assumed probability that a label is flipped (default 0.1). */
  readonly labelSmoothing?: number
  /** The weight of a negative log-likelihood term on the chosen response, as in RPO. */
  readonly nllWeight: number
  readonly optimiser: Optimiser
  readonly learningRate: number
  readonly steps: number
}

/**
 * Full-batch training of the toy policy on one preference pair, recorded at every step from the start. Deterministic.
 *
 * @param features - The features φ_k, one row per response (K × m).
 * @param theta0 - The starting parameters (m), which define the reference policy.
 * @param options - The pair, the loss and its β, the NLL weight, the optimiser, its step size and the steps.
 * @returns steps + 1 snapshots.
 */
export function preferenceTrace(
  features: readonly (readonly number[])[],
  theta0: readonly number[],
  options: PreferenceOptions,
): PreferenceSnapshot[] {
  const { chosen: w, rejected: l, beta, loss: kind, nllWeight, steps } = options
  const phi = tensor(features.map((r) => [...r]))
  const logpOf = (theta: Value): Value => logSoftmax(matmul(phi, theta))
  const at = (logp: Value, k: number): Value => sliceAxis(logp, 0, k, k + 1)
  const logRef = [...toFlat(logpOf(tensor([...theta0])) as Tensor)]
  const ref = logRef.map(Math.exp)
  const preferenceTerm = (loss: PreferenceLoss, pw: Value, pl: Value): Value => {
    const batch = { policyChosen: pw, policyRejected: pl, referenceChosen: [logRef[w]], referenceRejected: [logRef[l]] }
    switch (loss) {
      case 'dpo':
        return dpo(batch, { beta })
      case 'cdpo':
        return dpo(batch, { beta, labelSmoothing: options.labelSmoothing ?? 0.1 })
      case 'ipo':
        return ipo(batch, { tau: beta })
      case 'hinge': {
        const h = sub(sub(pw, logRef[w]), sub(pl, logRef[l]))
        return sum(relu(sub(1, mul(h, beta))))
      }
      case 'orpo':
        return orpo(pw, pl, { lambda: beta })
      case 'kto':
        return kto(concat([pw, pl]), [logRef[w], logRef[l]], [1, 0], { beta })
      case 'simpo':
        return simpo(pw, pl, { beta, gamma: 0 })
    }
  }
  const objective = valueAndGrad((theta: Value): Value => {
    const logp = logpOf(theta)
    const pw = at(logp, w)
    const pl = at(logp, l)
    const term = preferenceTerm(kind, pw, pl)
    return nllWeight ? add(term, mul(neg(pw), nllWeight)) : term
  })
  const opt = optimiserOf(options.optimiser, options.learningRate)
  let theta: Value = tensor([...theta0])
  let state = opt.init(theta)
  const out: PreferenceSnapshot[] = []
  for (let t = 0; ; t++) {
    const { value, grad } = objective(theta)
    const logp = [...toFlat(logpOf(theta) as Tensor)]
    const probs = logp.map(Math.exp)
    const rw = beta * (logp[w] - logRef[w])
    const rl = beta * (logp[l] - logRef[l])
    out.push({
      step: t,
      probs,
      loss: item(value),
      logpChosen: logp[w],
      logpRejected: logp[l],
      margin: rw - rl,
      accuracy: rw > rl ? 1 : 0,
      ...entropyAndKl(probs, ref),
    })
    if (t === steps) return out
    const step = opt.update(grad as Tensor, state, theta)
    state = step.state
    theta = applyUpdates(theta, step.updates) as Value
  }
}

/** pass@k of a prompt solved by one sample with probability p: 1 − (1 − p)^k. */
export const passAtKExact = (p: number, k: number): number =>
  p >= 1 ? (k > 0 ? 1 : 0) : -Math.expm1(k * Math.log1p(-p))

/**
 * The coverage problem of reinforcement learning with verifiable rewards: X prompts share S strategies, and strategy s
 * solves prompt x when C[x][s] = 1, each entry drawn independently with probability `density`.
 */
export interface CoverageProblem {
  readonly prompts: number
  readonly strategies: number
  /** C, X × S of 0/1. */
  readonly solves: number[][]
}

/** Draw the coverage problem's solves matrix from the seed. */
export function coverageProblem(options: {
  prompts: number
  strategies: number
  density: number
  seed: number
}): CoverageProblem {
  const { prompts, strategies, density, seed } = options
  const u = [...toFlat(uniform(keyFromPath(seed, 'coverage', 'solves'), [prompts, strategies]))]
  const solves = Array.from({ length: prompts }, (_, x) =>
    Array.from({ length: strategies }, (_, s) => (u[x * strategies + s] < density ? 1 : 0)),
  )
  return { prompts, strategies, solves }
}

/** Each prompt's chance that one sample solves it: p_x = Σ_s π(s) C[x][s]. */
export const solveProbabilities = (problem: CoverageProblem, pi: readonly number[]): number[] =>
  problem.solves.map((row) => row.reduce((a, c, s) => a + c * pi[s], 0))

/** The variants of the coverage figure. */
export type Variant = 'grpo' | 'dr-grpo' | 'dapo'

/** Everything the coverage figure draws, per step where it changes. */
export interface CoverageRun {
  /** How many prompts each strategy solves. */
  readonly solvedBy: number[]
  /** Prompts that no strategy solves. */
  readonly unsolvable: number
  /** Each prompt's single-sample success rate p_x, per step. */
  readonly p: number[][]
  /** Prompts ordered by their success rate under the base policy. */
  readonly order: number[]
  /** π(strategy) per step. */
  readonly pi: number[][]
  /** The expected reward (pass@1) per step. */
  readonly reward: number[]
  /** The sampled share of equal-reward groups per step. */
  readonly zero: number[]
  /** The expected share of equal-reward groups, 1 − (1 − p)^G + p^G averaged over prompts, per step. */
  readonly expectedZero: number[]
  readonly entropy: number[]
  readonly kl: number[]
}

/**
 * GRPO, Dr. GRPO or DAPO on a freshly drawn coverage problem, with the per-step statistics the figure plots.
 *
 * @param options - The problem's size and density, the variant, its group size, step size, KL weight, steps and seed.
 * @returns The run.
 */
export function coverageRun(options: {
  readonly prompts: number
  readonly strategies: number
  readonly density: number
  readonly variant: Variant
  readonly groupSize: number
  readonly learningRate: number
  readonly beta: number
  readonly steps: number
  readonly seed: number
}): CoverageRun {
  const { prompts: X, strategies: S, variant, groupSize: G, seed } = options
  const problem = coverageProblem({ prompts: X, strategies: S, density: options.density, seed })
  const snaps = grpoTrace(
    problem,
    {
      groupSize: G,
      learningRate: options.learningRate,
      seed,
      beta: options.beta,
      ...(variant === 'dr-grpo' ? { scale: 'none' as const } : {}),
      ...(variant === 'dapo' ? { clip: { low: 0.2, high: 0.28 }, dynamicSampling: true } : {}),
    },
    options.steps,
  )
  const solvedBy = Array.from({ length: S }, (_, s) => problem.solves.reduce((a, row) => a + row[s], 0))
  const unsolvable = problem.solves.filter((row) => row.every((c) => c === 0)).length
  const p = snaps.map((s) => solveProbabilities(problem, s.probs))
  // The probability that a group of G is all failures or all successes, averaged over prompts.
  const expectedZero = p.map((px) => px.reduce((a, v) => a + 1 - passAtKExact(v, G) + v ** G, 0) / X)
  const order = Array.from({ length: X }, (_, x) => x).sort((a, b) => p[0][b] - p[0][a])
  return {
    solvedBy,
    unsolvable,
    p,
    order,
    pi: snaps.map((s) => s.probs),
    reward: snaps.map((s) => s.meanReward),
    zero: snaps.map((s) => s.fracZeroStd),
    expectedZero,
    entropy: snaps.map((s) => s.entropy),
    kl: snaps.map((s) => s.kl),
  }
}

/** GRPO's variants: the advantage's scale, the clipping range and dynamic sampling. */
export interface GrpoOptions {
  readonly groupSize: number
  readonly learningRate: number
  readonly seed: number
  readonly optimiser?: Optimiser
  /** The weight of the k3 KL penalty to the starting policy. */
  readonly beta?: number
  /** One ε for both sides, or DAPO's decoupled range. */
  readonly clip?: number | { readonly low: number; readonly high: number }
  /** 'group-std' (GRPO) or 'none' (Dr. GRPO). */
  readonly scale?: 'group-std' | 'none'
  /** Drop groups whose rewards are all equal, as DAPO does. */
  readonly dynamicSampling?: boolean
}

/** One step of `grpoTrace`. */
export interface GrpoSnapshot {
  readonly step: number
  /** π(strategy), shared by every prompt. */
  readonly probs: number[]
  /** The expected reward, averaged over prompts (exact). */
  readonly meanReward: number
  /** The share of the step's groups whose rewards were all equal (0 at step 0). */
  readonly fracZeroStd: number
  readonly entropy: number
  readonly kl: number
}

/** GRPO's advantages of one group: centred on the group mean, divided by the group standard deviation + 1e-4. */
function groupAdvantages(rewards: readonly number[], scale: 'group-std' | 'none'): number[] {
  const G = rewards.length
  const mean = rewards.reduce((a, b) => a + b, 0) / G
  const centred = rewards.map((r) => r - mean)
  if (scale === 'none') return centred
  const std = Math.sqrt(centred.reduce((a, c) => a + c * c, 0) / G)
  return centred.map((c) => c / (std + 1e-4))
}

/**
 * GRPO on the coverage problem: each step samples a group of G strategies for every prompt from the current policy,
 * scores them by the group advantages and takes one optimiser step on the clipped surrogate (with Schulman's k3 KL
 * penalty when β > 0). Every prompt shares the logits θ, so the surrogate sums the per-strategy sample counts and the
 * positive and negative advantages over prompts. Step t draws from `keyFromPath(seed, 'grpo', t)`.
 *
 * @param problem - The coverage problem.
 * @param options - The group size, step size, seed and the variant's options.
 * @param steps - The number of steps.
 * @returns steps + 1 snapshots, from the uniform start.
 */
export function grpoTrace(problem: CoverageProblem, options: GrpoOptions, steps: number): GrpoSnapshot[] {
  const { groupSize: G, beta = 0, scale = 'group-std', dynamicSampling = false } = options
  const c = options.clip ?? 0.2
  const { low, high } = typeof c === 'number' ? { low: c, high: c } : c
  const X = problem.prompts
  const S = problem.strategies
  const opt = optimiserOf(options.optimiser ?? 'adam', options.learningRate)
  let theta: Value = tensor(new Array<number>(S).fill(0))
  let state = opt.init(theta)
  const policy = (th: Value) => [...toFlat(exp(logSoftmax(th)) as Tensor)]
  const ref = policy(theta)
  const logRef = tensor(ref.map(Math.log))
  const snapshot = (step: number, probs: number[], fracZeroStd: number): GrpoSnapshot => {
    const p = solveProbabilities(problem, probs)
    return { step, probs, meanReward: p.reduce((a, b) => a + b, 0) / X, fracZeroStd, ...entropyAndKl(probs, ref) }
  }
  const out: GrpoSnapshot[] = [snapshot(0, ref, 0)]
  for (let t = 1; t <= steps; t++) {
    const old = policy(theta)
    const actions = categorical(keyFromPath(options.seed, 'grpo', t), old, [X, G]).data
    const positive = new Array<number>(S).fill(0)
    const negative = new Array<number>(S).fill(0)
    const counts = new Array<number>(S).fill(0)
    let zeroStd = 0
    for (let x = 0; x < X; x++) {
      const group = Array.from({ length: G }, (_, i) => Number(actions[x * G + i]))
      const rewards = group.map((a) => problem.solves[x][a])
      const equal = rewards.every((r) => r === rewards[0])
      if (equal) zeroStd++
      if (equal && dynamicSampling) continue
      const adv = groupAdvantages(rewards, scale)
      group.forEach((a, i) => {
        counts[a]++
        if (adv[i] >= 0) positive[a] += adv[i]
        else negative[a] += adv[i]
      })
    }
    const N = counts.reduce((a, b) => a + b, 0)
    if (N > 0) {
      const logOld = tensor(old.map(Math.log))
      const pos = tensor(positive)
      const neg_ = tensor(negative)
      const cnt = tensor(counts)
      const objective = valueAndGrad((th: Value): Value => {
        const logp = logSoftmax(th)
        const ratio = exp(sub(logp, logOld))
        const clipped = clip(ratio, 1 - low, 1 + high)
        let total: Value = neg(add(dot(minimum(ratio, clipped), pos), dot(maximum(ratio, clipped), neg_)))
        if (beta > 0) {
          // k3 = π_ref/π − log(π_ref/π) − 1 at each sample, weighted by how often each strategy was drawn.
          const logRatio = sub(logRef, logp)
          total = add(total, mul(dot(sub(sub(exp(logRatio), logRatio), 1), cnt), beta))
        }
        return mul(total, 1 / N)
      })
      const { grad } = objective(theta)
      const step = opt.update(grad as Tensor, state, theta)
      state = step.state
      theta = applyUpdates(theta, step.updates) as Value
    }
    out.push(snapshot(t, policy(theta), zeroStd / X))
  }
  return out
}
