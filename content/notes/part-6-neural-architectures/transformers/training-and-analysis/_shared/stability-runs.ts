/**
 * The instability study of the note on training stability at scale: the toy character model of `char-model.ts`
 * trained twice at the same constant learning rate (after a 10-step warmup), once plainly (AdamW without weight decay,
 * no z-loss, no cap) and once with the chosen remedies (decoupled weight decay, an auxiliary z-loss on the output
 * logits, a soft cap on the attention logits), reading the largest attention logit, the mean $\log Z$ and the held-out
 * loss every 5 steps.
 */
import { constantSchedule, joinSchedules, linearSchedule } from 'omai-engine/optim'
import { type CharCurves, trainCharModel } from './char-model'

/** The input of {@link compareStability}. */
export interface StabilityInput {
  readonly steps: number
  readonly learningRate: number
  /** The remedies of the second run. */
  readonly weightDecay: number
  readonly zLoss: number
  /** Attention soft cap (0 for none). */
  readonly softCap: number
  readonly seed: number
}

/** The two runs. */
export interface StabilityResult {
  readonly input: StabilityInput
  readonly plain: CharCurves
  readonly treated: CharCurves
}

/** Train the plain and the treated model (about 1 s each at 150 steps). */
export function compareStability(
  input: StabilityInput,
  progress: (fraction: number) => void = () => {},
): StabilityResult {
  const steps = Math.max(10, Math.round(input.steps))
  const rate = joinSchedules([linearSchedule(0, input.learningRate, 10), constantSchedule(input.learningRate)], [10])
  const base = { steps, learningRate: rate, seed: input.seed, every: 5 }
  const plain = trainCharModel({ ...base, weightDecay: 0 }, (f) => progress(f / 2))
  const treated = trainCharModel(
    { ...base, weightDecay: input.weightDecay, zLoss: input.zLoss, softCap: input.softCap },
    (f) => progress(0.5 + f / 2),
  )
  return { input, plain, treated }
}
