/**
 * The sweep of the AggregatorSweep figure, run in the site's stage worker: one crowd from the engine's `crowdLabels`
 * per grid value, aggregated by majority vote, one-coin and full Dawid–Skene, GLAD and MACE.
 */
import { type AggregationInput, type AggregationResult, aggregationSweep } from '../_shared/aggregation'

/** The input of {@link aggregationSweepStage}, with a tag naming the settings. */
export type AggregationSweepInput = AggregationInput & { readonly tag: string }

/** The sweep, with the tag of the settings it was made with. */
export function aggregationSweepStage(
  input: AggregationSweepInput,
  progress: (fraction: number) => void,
): AggregationResult & { readonly tag: string } {
  return { tag: input.tag, ...aggregationSweep(input, progress) }
}
