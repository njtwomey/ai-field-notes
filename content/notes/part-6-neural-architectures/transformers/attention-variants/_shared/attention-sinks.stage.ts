/** The attention-sink study in the site's stage worker (see `attention-sinks.ts`). */
import { type SinkInput, type SinkResult, trainSinkModel } from './attention-sinks'

/** Runs {@link trainSinkModel} for the figure. */
export function sinks(input: SinkInput, progress: (fraction: number) => void): SinkResult {
  return trainSinkModel(input, progress)
}
