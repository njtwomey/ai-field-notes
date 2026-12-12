/** The schedule race in the site's stage worker (see `schedule-runs.ts`). */
import { raceSchedules, type ScheduleRaceInput, type ScheduleRaceResult } from './schedule-runs'

/** Runs {@link raceSchedules} for the figure. */
export function race(input: ScheduleRaceInput, progress: (fraction: number) => void): ScheduleRaceResult {
  return raceSchedules(input, progress)
}
