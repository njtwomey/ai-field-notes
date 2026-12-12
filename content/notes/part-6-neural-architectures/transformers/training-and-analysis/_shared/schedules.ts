/**
 * Learning-rate schedules for the transformer training notes, composed from omai-engine's schedules: linear warmup
 * then cosine decay (`warmupCosineDecay`), warmup then a constant rate, and warmup-stable-decay, which holds the peak
 * rate and decays only over a final cooldown. `warmupStableDecay` stands in for a missing omai-engine schedule (see
 * OMAI_ENGINE_GAPS.md); its linear cooldown is `linearSchedule`, and its (1 - sqrt) cooldown follows Hägele et al.
 * (2024).
 */
import {
  constantSchedule,
  joinSchedules,
  type LearningRateSchedule,
  linearSchedule,
  warmupCosineDecay,
} from 'omai-engine/optim'

/** The shape of a warmup-stable-decay cooldown: linear, or $1 - \sqrt{t / T_c}$. */
export type Cooldown = 'linear' | 'sqrt'

/**
 * Linear warmup from 0 to `peak` over `warmupSteps`, the peak held until `decaySteps` before `totalSteps`, then a
 * cooldown to `end` (default 0).
 */
export function warmupStableDecay(options: {
  readonly peak: number
  readonly warmupSteps: number
  readonly totalSteps: number
  readonly decaySteps: number
  readonly end?: number
  readonly cooldown?: Cooldown
}): LearningRateSchedule {
  const { peak, warmupSteps, totalSteps } = options
  const decay = Math.max(1, Math.min(options.decaySteps, totalSteps - warmupSteps))
  const end = options.end ?? 0
  const cool: LearningRateSchedule =
    options.cooldown === 'sqrt'
      ? (t) => end + (peak - end) * (1 - Math.sqrt(Math.min(1, Math.max(0, t) / decay)))
      : linearSchedule(peak, end, decay)
  return joinSchedules(
    [linearSchedule(0, peak, warmupSteps), constantSchedule(peak), cool],
    [warmupSteps, totalSteps - decay],
  )
}

/** The schedules compared in the figures. */
export type ScheduleId = 'cosine' | 'wsd' | 'constant'

/** What the three schedules share: the peak, the warmup and the run length; the cooldown is WSD's alone. */
export interface ScheduleSpec {
  readonly peak: number
  readonly warmup: number
  readonly steps: number
  /** WSD's cooldown as a fraction of the run. */
  readonly cooldown: number
  readonly shape: Cooldown
}

/** Cosine decays to this fraction of the peak, as in GPT-3 and Llama. */
export const COSINE_FLOOR = 0.1

/** The schedule of one id. */
export function scheduleOf(id: ScheduleId, s: ScheduleSpec): LearningRateSchedule {
  const warmupSteps = Math.max(1, Math.min(Math.round(s.warmup), s.steps - 1))
  if (id === 'cosine')
    return warmupCosineDecay({ start: 0, peak: s.peak, end: COSINE_FLOOR * s.peak, warmupSteps, totalSteps: s.steps })
  if (id === 'constant')
    return joinSchedules([linearSchedule(0, s.peak, warmupSteps), constantSchedule(s.peak)], [warmupSteps])
  return warmupStableDecay({
    peak: s.peak,
    warmupSteps,
    totalSteps: s.steps,
    decaySteps: Math.round(s.cooldown * s.steps),
    cooldown: s.shape,
  })
}

/** The schedule at every step from 0 to `steps`. */
export const scheduleCurve = (id: ScheduleId, s: ScheduleSpec): number[] =>
  Array.from({ length: s.steps + 1 }, (_, t) => scheduleOf(id, s)(t))

/** The sum of the learning rate over the run: how far, in units of rate times steps, the schedule lets the weights move. */
export const scheduleArea = (id: ScheduleId, s: ScheduleSpec): number =>
  scheduleCurve(id, s)
    .slice(0, s.steps)
    .reduce((a, b) => a + b, 0)
