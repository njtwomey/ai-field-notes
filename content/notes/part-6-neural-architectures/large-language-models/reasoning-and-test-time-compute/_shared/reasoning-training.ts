/**
 * A toy of reinforcement learning on a reasoning task, for the training-reasoning-models figure. The policy chooses how
 * long to think before answering, one of a few lengths; a prompt needs a length R drawn from a log-normal law, and an
 * answer is right with probability 0.9 when the policy thought at least R tokens and 0.1 (a guess) when it did not.
 * GRPO trains the softmax over lengths against the verifier's reward minus an optional length penalty. Composed from
 * omai-engine calls: `grpoAlgorithm` for the training, `normal` and `uniform` for prompts and luck, `ndtr` for the
 * expected accuracy.
 */
import { grpoAlgorithm, type GrpoTask } from 'omai-engine/agents'
import { ndtr } from 'omai-engine/numerics/special'
import { foldIn, keyFromPath, normal, uniform } from 'omai-engine/random'
import { exp, logSoftmax, tensor, toFlat, type Tensor, type Value } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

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
const START_LOGITS = tensor([...START])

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

/**
 * GRPO on the length toy (the engine's `grpoAlgorithm`): sample prompts and groups, standardise rewards within each
 * group, one on-policy Adam step per batch.
 */
export function lengthTraining(
  input: LengthTrainingInput,
  progress: (fraction: number) => void = () => {},
): LengthTrainingRun {
  const { steps, groupSize: G, prompts: X, lengthPenalty, seed } = input
  const acc = accuracyAt(LENGTHS)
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
  const start = policy(START_LOGITS)
  push(start, record(start).passAt1 - (lengthPenalty * record(start).meanLength) / 1000, 0)
  // The verifier: each row is one prompt, which needs a length drawn from the log-normal law; a response is right with
  // probability SOLVE when it thought long enough and GUESS when it did not, less the length penalty.
  const task: GrpoTask = {
    responses: LENGTHS.length,
    reward: (responses, key) => {
      const need = flat(normal(foldIn(key, 0), [X])).map((z) => NEED_MEDIAN * Math.exp(NEED_SPREAD * z))
      const luck = flat(uniform(foldIn(key, 1), [X * G]))
      const chosen = flat(responses)
      return Array.from({ length: X }, (_, x) =>
        Array.from({ length: G }, (_, i) => {
          const L = LENGTHS[chosen[x * G + i] ?? 0] ?? 0
          const right = (luck[x * G + i] ?? 1) < (L >= (need[x] ?? 0) ? SOLVE : GUESS) ? 1 : 0
          return right - (lengthPenalty * L) / 1000
        }),
      )
    },
  }
  const grpo = grpoAlgorithm(task, {
    groupSize: G,
    prompts: X,
    learningRate: input.learningRate,
    initialLogits: START,
    steps,
  })
  const tracked: typeof grpo = {
    ...grpo,
    step: (state, ctx) => {
      const next = grpo.step(state, ctx)
      push(policy(next.logits), next.reward, next.equalGroups)
      if (next.step % 25 === 0) progress(next.step / steps)
      return next
    },
  }
  runAlgorithm(tracked, { maxSteps: steps, key: keyFromPath(seed, 'grpo') })
  progress(1)
  return { lengths: [...LENGTHS], probs, meanLength, passAt1, reward, equalGroups }
}
