/**
 * A toy of reinforcement learning on a reasoning task, for the training-reasoning-models figure. The policy chooses how
 * long to think before answering, one of a few lengths; a prompt needs a length R drawn from a log-normal law, and an
 * answer is right with probability 0.9 when the policy thought at least R tokens and 0.1 (a guess) when it did not.
 * GRPO trains the softmax over lengths against the verifier's reward minus an optional length penalty. Composed from
 * omai-engine calls (`valueAndGrad`, `logSoftmax`, `adam`, `categorical`, `normal`, `uniform`, `ndtr`); GRPO
 * itself stands in for the engine's missing `grpoAlgorithm` (OMAI_ENGINE_GAPS.md, TR-6).
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { ndtr } from 'omai-engine/numerics/special'
import { adam, applyUpdates } from 'omai-engine/optim'
import { categorical, keyFromPath, normal, uniform } from 'omai-engine/random'
import { dot, exp, logSoftmax, mul, neg, tensor, toFlat, type Tensor, type Value } from 'omai-engine/tensor'

/** The thinking lengths the policy chooses between, in tokens. */
export const LENGTHS = [250, 500, 1000, 2000, 4000, 8000, 16000]
/** The median and log-scale spread of the length a prompt needs. */
export const NEED_MEDIAN = 2000
export const NEED_SPREAD = 1
/** The chance of a right answer with enough thinking, and of a lucky guess without it. */
export const SOLVE = 0.9
export const GUESS = 0.1
/** The starting logits: the base model mostly answers after a short chain of thought. */
export const START = LENGTHS.map((_, j) => -1 * j)

const flat = (v: unknown): number[] => [...toFlat(v as Tensor)]

/** The expected accuracy of thinking for L tokens, over the prompt distribution. */
export const accuracyAt = (lengths: readonly number[]): number[] =>
  flat(ndtr(lengths.map((L) => Math.log(L / NEED_MEDIAN) / NEED_SPREAD))).map((f) => GUESS + (SOLVE - GUESS) * f)

/** Input of {@link lengthTraining}. */
export interface LengthTrainingInput {
  readonly steps: number
  readonly learningRate: number
  /** Responses per prompt, G. */
  readonly groupSize: number
  /** Prompts per step. */
  readonly prompts: number
  /** Reward lost per 1,000 thinking tokens. */
  readonly lengthPenalty: number
  readonly seed: number
}

/** The run, recorded at every step from the base policy. */
export interface LengthTrainingRun {
  readonly lengths: number[]
  /** The policy over lengths, per step. */
  readonly probs: number[][]
  /** The expected thinking length, per step. */
  readonly meanLength: number[]
  /** The expected accuracy of one sample (pass@1), per step. */
  readonly passAt1: number[]
  /** The batch's mean reward (accuracy minus the length penalty), per step. */
  readonly reward: number[]
  /** The share of groups whose rewards were all equal (no gradient), per step. */
  readonly equalGroups: number[]
}

/** GRPO on the length toy: sample prompts and groups, standardise rewards within each group, one Adam step each. */
export function lengthTraining(
  input: LengthTrainingInput,
  progress: (fraction: number) => void = () => {},
): LengthTrainingRun {
  const { steps, groupSize: G, prompts: X, lengthPenalty, seed } = input
  const acc = accuracyAt(LENGTHS)
  const opt = adam({ learningRate: input.learningRate })
  let theta: Value = tensor([...START])
  let state = opt.init(theta)
  const policy = (th: Value) => flat(exp(logSoftmax(th)))
  const record = (probs: number[]) => ({
    meanLength: probs.reduce((a, p, j) => a + p * LENGTHS[j], 0),
    passAt1: probs.reduce((a, p, j) => a + p * acc[j], 0),
  })
  const probs: number[][] = []
  const meanLength: number[] = []
  const passAt1: number[] = []
  const reward: number[] = []
  const equalGroups: number[] = []
  const push = (p: number[], r: number, eq: number) => {
    const s = record(p)
    probs.push(p)
    meanLength.push(s.meanLength)
    passAt1.push(s.passAt1)
    reward.push(r)
    equalGroups.push(eq)
  }
  const start = policy(theta)
  push(start, record(start).passAt1 - (lengthPenalty * record(start).meanLength) / 1000, 0)
  for (let t = 1; t <= steps; t++) {
    const pi = policy(theta)
    const need = flat(normal(keyFromPath(seed, 1, t), [X])).map((z) => NEED_MEDIAN * Math.exp(NEED_SPREAD * z))
    const choice = flat(categorical(keyFromPath(seed, 2, t), pi, [X * G]))
    const luck = flat(uniform(keyFromPath(seed, 3, t), [X * G]))
    const advantage = new Array<number>(LENGTHS.length).fill(0)
    let total = 0
    let equal = 0
    for (let x = 0; x < X; x++) {
      const r: number[] = []
      const a: number[] = []
      for (let i = 0; i < G; i++) {
        const j = choice[x * G + i]
        const L = LENGTHS[j]
        const right = luck[x * G + i] < (L >= need[x] ? SOLVE : GUESS) ? 1 : 0
        r.push(right - (lengthPenalty * L) / 1000)
        a.push(j)
      }
      const mean = r.reduce((s, v) => s + v, 0) / G
      const sd = Math.sqrt(r.reduce((s, v) => s + (v - mean) ** 2, 0) / G)
      total += mean
      if (sd < 1e-9) {
        equal++
        continue
      }
      for (let i = 0; i < G; i++) advantage[a[i]] += (r[i] - mean) / sd
    }
    // One on-policy step: the importance ratio is 1, so the clipped objective is Σ_i A_i log π(L_i) / (X G).
    const weights = tensor(advantage)
    const objective = valueAndGrad((th: Value): Value => mul(neg(dot(logSoftmax(th), weights)), 1 / (X * G)))
    const { grad } = objective(theta)
    const update = opt.update(grad as Tensor, state, theta)
    state = update.state
    theta = applyUpdates(theta, update.updates) as Value
    push(policy(theta), total / X, equal / X)
    if (t % 25 === 0) progress(t / steps)
  }
  progress(1)
  return { lengths: [...LENGTHS], probs, meanLength, passAt1, reward, equalGroups }
}
