/**
 * The schedule race of the note on optimisers and schedules for transformers: the toy character model of
 * `char-model.ts` trained with AdamW under cosine decay, warmup-stable-decay and (optionally) a constant rate, all with
 * the same peak rate, warmup and number of steps.
 */
import { type CharCurves, trainCharModel } from './char-model'
import { type Cooldown, type ScheduleId, scheduleOf } from './schedules'

/** The input of {@link raceSchedules}. */
export interface ScheduleRaceInput {
  readonly steps: number
  readonly peak: number
  readonly warmup: number
  /** WSD's cooldown as a fraction of the run. */
  readonly cooldown: number
  readonly shape: Cooldown
  /** Also train with a constant rate after warmup. */
  readonly constant: boolean
  readonly seed: number
}

/** One schedule's run. */
export interface ScheduleRun {
  readonly id: ScheduleId
  readonly curves: CharCurves
}

/** The runs of one race. */
export interface ScheduleRaceResult {
  readonly input: ScheduleRaceInput
  readonly runs: ScheduleRun[]
}

/** Train one model per schedule (about 0.8 s each at 240 steps) and read its held-out loss every 10 steps. */
export function raceSchedules(
  input: ScheduleRaceInput,
  progress: (fraction: number) => void = () => {},
): ScheduleRaceResult {
  const ids: ScheduleId[] = input.constant ? ['cosine', 'wsd', 'constant'] : ['cosine', 'wsd']
  const steps = Math.max(20, Math.round(input.steps))
  const spec = { ...input, steps }
  const runs = ids.map((id, i) => ({
    id,
    curves: trainCharModel(
      {
        steps,
        learningRate: scheduleOf(id, spec),
        weightDecay: 0.1,
        clipNorm: 1,
        seed: input.seed,
        every: 10,
        attention: false,
      },
      (f) => progress((i + f) / ids.length),
    ),
  }))
  return { input, runs }
}
